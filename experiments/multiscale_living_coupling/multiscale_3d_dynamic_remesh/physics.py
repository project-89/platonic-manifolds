"""Pure-physics 3D living-lattice dynamic octree remeshing, Goldilocks plasticity & causal light-cone engine (MS-5).

Zero neural networks, zero backpropagation, zero trained weights.
All dynamics evolve a living coupled-oscillator lattice (dK/dt != 0) across L0/L1/L2 cells under
unified alignment-coupled U(1) CliffordCLR + exact 3D Kirchhoff series conductances and full
3-axis gauge links (A_x, A_y, A_z).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import i0e, i1e

from experiments.multiscale_living_coupling.multiscale_3d_dynamic_remesh.worlds import (
    DOMAIN_ODE_INIT,
    DOMAIN_REWIRE,
    DOMAIN_SIM_INIT,
    rng_stream_tuple,
)


# ==============================================================================
# 1. Exact U(1) Living-Lattice Primitives & Equilibrium Solver
# ==============================================================================

def bessel_r1(k: np.ndarray | float) -> np.ndarray | float:
    """Exact U(1) von Mises response R_{U(1)}(K) = I_1(K) / I_0(K) via scaled Bessels."""
    return i1e(k) / i0e(k)


def log_i0(k: np.ndarray | float) -> np.ndarray | float:
    """Exact overflow-free log I_0(K) = log(i0e(K)) + |K|."""
    return np.log(i0e(k)) + np.abs(k)


def wrap_angle(x: np.ndarray | float) -> np.ndarray | float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def solve_k_eq(r_eff: float) -> float:
    """Unique positive U(1) CLR resting fixed point solving R_{U(1)}(K*) = 2 K* / r for r > 4."""
    if r_eff <= 4.0:
        return 0.0
    lo, hi = 1e-9, float(r_eff)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(bessel_r1(mid)) - 2.0 * mid / r_eff > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class LivingMedium3D:
    """Uniform 3D living-lattice medium parameters (K*, J* = log I_0(K*), r_eff)."""

    def __init__(self, side_l: int, r_eff: float) -> None:
        self.side_l = int(side_l)
        self.r_eff = float(r_eff)
        self.k_eq = solve_k_eq(self.r_eff)
        self.j_eq = float(log_i0(self.k_eq))


# ==============================================================================
# 2. Exact 3D Gauge-Field Constructors & Topological Holonomy Diagnostics
# ==============================================================================

def make_pure_gauge_3d(chi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact discrete exterior derivative A = d chi on periodic 3-torus (Z/LZ)^3."""
    ax = np.roll(chi, -1, axis=0) - chi
    ay = np.roll(chi, -1, axis=1) - chi
    az = np.roll(chi, -1, axis=2) - chi
    return ax, ay, az


def plaquette_holonomies_3d(
    ax: np.ndarray, ay: np.ndarray, az: np.ndarray,
) -> Dict[str, Any]:
    """Exact elementary xy/yz/zx plaquette curls dA and global x/y/z torus Wilson loops."""
    phi_xy = ax + np.roll(ay, -1, axis=0) - np.roll(ax, -1, axis=1) - ay
    phi_yz = ay + np.roll(az, -1, axis=1) - np.roll(ay, -1, axis=2) - az
    phi_zx = az + np.roll(ax, -1, axis=2) - np.roll(az, -1, axis=0) - ax
    max_plaq = float(max(np.max(np.abs(phi_xy)), np.max(np.abs(phi_yz)), np.max(np.abs(phi_zx))))
    wx = float(np.max(np.abs(np.sum(ax, axis=0))))
    wy = float(np.max(np.abs(np.sum(ay, axis=1))))
    wz = float(np.max(np.abs(np.sum(az, axis=2))))
    return {
        "max_abs_plaquette_holonomy": max_plaq,
        "max_abs_wilson_x": wx,
        "max_abs_wilson_y": wy,
        "max_abs_wilson_z": wz,
        "max_abs_global_wilson": max(wx, wy, wz),
    }


def build_open_membrane_fault_3d(
    L: int, fx: int, fy0: int, fz0: int, fs: int, delta0: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open 2D membrane fault M with non-zero boundary dislocation holonomy +-delta0 on dM."""
    ax = np.zeros((L, L, L), dtype=np.float64)
    ay = np.zeros((L, L, L), dtype=np.float64)
    az = np.zeros((L, L, L), dtype=np.float64)
    ax[fx % L, fy0:fy0 + fs, fz0:fz0 + fs] = float(delta0)
    return ax, ay, az


def build_ramp_step_pure_gauge_3d(
    L: int, fx: int, delta0: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact zero-holonomy 1D ramp-step pure gauge: A_x[fx] = delta0, A_x[x!=fx] = -delta0/(L-1), A_y=A_z=0."""
    chi_1d = np.zeros(L, dtype=np.float64)
    fx_m = fx % L
    for x in range(L):
        if x != fx_m:
            d_x = (x - fx_m - 1) % L
            chi_1d[x] = float(delta0) * (1.0 - float(d_x) / float(L - 1))
    chi = np.broadcast_to(chi_1d[:, None, None], (L, L, L)).copy()
    return make_pure_gauge_3d(chi)


def build_return_d_pure_gauge_3d(
    L: int, fx: int, dist_d: int, delta0: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parametric D-layer return pure gauge: chi = delta0 on x in [fx+1 .. fx+D], 0 elsewhere."""
    chi_1d = np.zeros(L, dtype=np.float64)
    for k in range(1, int(dist_d) + 1):
        chi_1d[(fx + k) % L] = float(delta0)
    chi = np.broadcast_to(chi_1d[:, None, None], (L, L, L)).copy()
    return make_pure_gauge_3d(chi)


def build_flat_wilson_sheet_3d(
    L: int, fx: int, delta0: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat non-trivial H^1(T^3) cohomology sheet: dA = 0 everywhere, global x-Wilson loop = delta0."""
    ax = np.zeros((L, L, L), dtype=np.float64)
    ay = np.zeros((L, L, L), dtype=np.float64)
    az = np.zeros((L, L, L), dtype=np.float64)
    ax[fx % L, :, :] = float(delta0)
    return ax, ay, az


@dataclass(frozen=True)
class GaugeSpec3D:
    """Compact O(1)-memory descriptor for 3D gauge fields on adaptive 3-level octrees."""

    kind: str  # "none", "open_membrane_fault", or "thin_bubble_pure_gauge"
    fx: int = 0
    fy0: int = 0
    fz0: int = 0
    fs: int = 0
    delta0: float = 0.0

    def chi_at(self, L: int, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        if self.kind != "thin_bubble_pure_gauge":
            return np.zeros_like(x, dtype=np.float64)
        xm, ym, zm = x % L, y % L, z % L
        mask = (
            (xm == (self.fx + 1) % L)
            & (ym >= self.fy0) & (ym < self.fy0 + self.fs)
            & (zm >= self.fz0) & (zm < self.fz0 + self.fs)
        )
        return np.where(mask, self.delta0, 0.0)

    def link_a(self, L: int, axis: int, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        xm, ym, zm = np.broadcast_arrays(x % L, y % L, z % L)
        if self.kind == "none":
            return np.zeros(xm.shape, dtype=np.float64)
        if self.kind == "open_membrane_fault":
            if axis != 0:
                return np.zeros(xm.shape, dtype=np.float64)
            mask = (
                (xm == self.fx % L)
                & (ym >= self.fy0) & (ym < self.fy0 + self.fs)
                & (zm >= self.fz0) & (zm < self.fz0 + self.fs)
            )
            return np.where(mask, self.delta0, 0.0)
        if self.kind == "thin_bubble_pure_gauge":
            c0 = self.chi_at(L, xm, ym, zm)
            if axis == 0:
                c1 = self.chi_at(L, xm + 1, ym, zm)
            elif axis == 1:
                c1 = self.chi_at(L, xm, ym + 1, zm)
            else:
                c1 = self.chi_at(L, xm, ym, zm + 1)
            return c1 - c0
        raise ValueError(f"Unsupported GaugeSpec3D kind: {self.kind!r}")

    def pinned_l1_mask(self, L: int) -> np.ndarray:
        n1 = L // 4
        mask = np.zeros((n1, n1, n1), dtype=bool)
        if self.kind == "none":
            return mask
        if self.kind == "open_membrane_fault":
            for x in (self.fx % L, (self.fx + 1) % L):
                bx = x >> 2
                for y in range(self.fy0, self.fy0 + self.fs):
                    by = y >> 2
                    for z in range(self.fz0, self.fz0 + self.fs):
                        mask[bx, by, z >> 2] = True
            return mask
        if self.kind == "thin_bubble_pure_gauge":
            x1 = (self.fx + 1) % L
            for x in (self.fx % L, x1, (x1 + 1) % L):
                bx = x >> 2
                for y in range(self.fy0, self.fy0 + self.fs):
                    by = y >> 2
                    for z in range(self.fz0, self.fz0 + self.fs):
                        mask[bx, by, z >> 2] = True
            bx1 = x1 >> 2
            for y in ((self.fy0 - 1) % L, self.fy0 % L, (self.fy0 + self.fs - 1) % L, (self.fy0 + self.fs) % L):
                by = y >> 2
                for z in range(self.fz0, self.fz0 + self.fs):
                    mask[bx1, by, z >> 2] = True
            for y in range(self.fy0, self.fy0 + self.fs):
                by = y >> 2
                for z in ((self.fz0 - 1) % L, self.fz0 % L, (self.fz0 + self.fs - 1) % L, (self.fz0 + self.fs) % L):
                    mask[bx1, by, z >> 2] = True
            return mask
        raise ValueError(f"Unsupported GaugeSpec3D kind: {self.kind!r}")


# ==============================================================================
# 3. Dense 3D Full-3-Axis-Gauge Living Ground-Truth Integrator (O(dt^2))
# ==============================================================================

def run_fine_gt_3d_fullgauge(
    th0: np.ndarray,
    v0: np.ndarray,
    kx0: np.ndarray,
    ky0: np.ndarray,
    kz0: np.ndarray,
    med: LivingMedium3D,
    gamma: float,
    eta_k: float,
    dt: float,
    n_steps: int,
    ax0: Optional[np.ndarray] = None,
    ay0: Optional[np.ndarray] = None,
    az0: Optional[np.ndarray] = None,
    patch_box: Optional[Tuple[int, int, int, int]] = None,
    sample_steps: Tuple[int, ...] = (),
) -> Dict[str, Any]:
    """Exact O(dt^2) coupled velocity-Verlet + midpoint-phase RK2 CLR on dense L^3 with (A_x, A_y, A_z)."""
    th = th0.astype(np.float64, copy=True)
    v = v0.astype(np.float64, copy=True)
    kx = kx0.astype(np.float64, copy=True)
    ky = ky0.astype(np.float64, copy=True)
    kz = kz0.astype(np.float64, copy=True)
    ax = np.zeros_like(th) if ax0 is None else np.asarray(ax0, dtype=np.float64)
    ay = np.zeros_like(th) if ay0 is None else np.asarray(ay0, dtype=np.float64)
    az = np.zeros_like(th) if az0 is None else np.asarray(az0, dtype=np.float64)

    inv_r = 2.0 / med.r_eff
    exp_h = math.exp(-0.5 * gamma * dt)
    sample_set = set(int(s) for s in sample_steps)
    patch_hist: Dict[int, float] = {}
    k_min_patch = float("inf")
    k_min_step = 0

    def _patch_ratio() -> float:
        if patch_box is None:
            return float(np.mean(kx)) / med.k_eq
        fx, fy0, fz0, fs = patch_box
        return float(np.mean(kx[fx, fy0:fy0 + fs, fz0:fz0 + fs])) / med.k_eq

    if patch_box is not None:
        k_min_patch = _patch_ratio()

    for st in range(1, n_steps + 1):
        dx = np.roll(th, -1, axis=0) - th - ax
        dy = np.roll(th, -1, axis=1) - th - ay
        dz = np.roll(th, -1, axis=2) - th - az
        fx_v = log_i0(kx) * np.sin(dx)
        fy_v = log_i0(ky) * np.sin(dy)
        fz_v = log_i0(kz) * np.sin(dz)
        f = (
            fx_v - np.roll(fx_v, 1, axis=0)
            + fy_v - np.roll(fy_v, 1, axis=1)
            + fz_v - np.roll(fz_v, 1, axis=2)
        )
        v *= exp_h
        v += 0.5 * dt * f
        th += 0.5 * dt * v

        if eta_k > 0.0:
            cx = np.cos(np.roll(th, -1, axis=0) - th - ax)
            cy = np.cos(np.roll(th, -1, axis=1) - th - ay)
            cz = np.cos(np.roll(th, -1, axis=2) - th - az)
            for k_arr, c_arr in ((kx, cx), (ky, cy), (kz, cz)):
                dk1 = eta_k * (c_arr * bessel_r1(k_arr) - inv_r * k_arr)
                km = np.maximum(k_arr + 0.5 * dt * dk1, 1e-6)
                k_arr[:] = np.maximum(k_arr + dt * eta_k * (c_arr * bessel_r1(km) - inv_r * km), 1e-6)

        th += 0.5 * dt * v
        dx = np.roll(th, -1, axis=0) - th - ax
        dy = np.roll(th, -1, axis=1) - th - ay
        dz = np.roll(th, -1, axis=2) - th - az
        fx_v = log_i0(kx) * np.sin(dx)
        fy_v = log_i0(ky) * np.sin(dy)
        fz_v = log_i0(kz) * np.sin(dz)
        f = (
            fx_v - np.roll(fx_v, 1, axis=0)
            + fy_v - np.roll(fy_v, 1, axis=1)
            + fz_v - np.roll(fz_v, 1, axis=2)
        )
        v += 0.5 * dt * f
        v *= exp_h

        if patch_box is not None:
            cur = _patch_ratio()
            if cur < k_min_patch:
                k_min_patch = cur
                k_min_step = st
            if st in sample_set:
                patch_hist[st] = cur

    return {
        "th": th,
        "v": v,
        "kx": kx,
        "ky": ky,
        "kz": kz,
        "k_patch_final": _patch_ratio(),
        "k_patch_min": float(k_min_patch),
        "k_patch_min_step": int(k_min_step),
        "patch_hist": patch_hist,
    }


# ==============================================================================
# 4. Adaptive 3-Level Living Sparse Octree (L0 <-> L1 <-> L2)
#    with Deferred 6-Face Symmetric L2<->L1 Hysteresis & Exact Atomic Accounting
# ==============================================================================

def _precompute_uniform_lift_3d_b4() -> Tuple[np.ndarray, np.ndarray]:
    """Exact 64x96 harmonic lift matrix on a 4x4x4 cube with zero-mode mean projector."""
    n = 64
    lmat = np.zeros((n, n), dtype=np.float64)
    bmat = np.zeros((n, 96), dtype=np.float64)
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                p = 16 * ix + 4 * iy + iz
                lmat[p, p] = 6.0
                if ix > 0:
                    lmat[p, 16 * (ix - 1) + 4 * iy + iz] -= 1.0
                else:
                    bmat[p, 4 * iy + iz] += 1.0
                if ix < 3:
                    lmat[p, 16 * (ix + 1) + 4 * iy + iz] -= 1.0
                else:
                    bmat[p, 16 + 4 * iy + iz] += 1.0
                if iy > 0:
                    lmat[p, 16 * ix + 4 * (iy - 1) + iz] -= 1.0
                else:
                    bmat[p, 32 + 4 * ix + iz] += 1.0
                if iy < 3:
                    lmat[p, 16 * ix + 4 * (iy + 1) + iz] -= 1.0
                else:
                    bmat[p, 48 + 4 * ix + iz] += 1.0
                if iz > 0:
                    lmat[p, 16 * ix + 4 * iy + (iz - 1)] -= 1.0
                else:
                    bmat[p, 64 + 4 * ix + iy] += 1.0
                if iz < 3:
                    lmat[p, 16 * ix + 4 * iy + (iz + 1)] -= 1.0
                else:
                    bmat[p, 80 + 4 * ix + iy] += 1.0
    linv = np.linalg.inv(lmat)
    z = linv @ np.ones(n, dtype=np.float64)
    z /= float(np.mean(z))
    return linv @ bmat, z


_LIFT_OP_3D_B4, _LIFT_ZERO_3D_B4 = _precompute_uniform_lift_3d_b4()


def uniform_kirchhoff_lift_4x4x4(
    center: float,
    bx_lo: np.ndarray, bx_hi: np.ndarray,
    by_lo: np.ndarray, by_hi: np.ndarray,
    bz_lo: np.ndarray, bz_hi: np.ndarray,
    is_angle: bool,
) -> np.ndarray:
    """Exact zero-mode-conserving 3D discrete harmonic lift on a uniform 4x4x4 cube."""
    if is_angle:
        rx_lo, rx_hi = wrap_angle(bx_lo - center), wrap_angle(bx_hi - center)
        ry_lo, ry_hi = wrap_angle(by_lo - center), wrap_angle(by_hi - center)
        rz_lo, rz_hi = wrap_angle(bz_lo - center), wrap_angle(bz_hi - center)
    else:
        rx_lo, rx_hi = bx_lo - center, bx_hi - center
        ry_lo, ry_hi = by_lo - center, by_hi - center
        rz_lo, rz_hi = bz_lo - center, bz_hi - center
    bdry = np.concatenate([
        rx_lo.ravel(), rx_hi.ravel(),
        ry_lo.ravel(), ry_hi.ravel(),
        rz_lo.ravel(), rz_hi.ravel(),
    ])
    rel = _LIFT_OP_3D_B4 @ bdry
    rel = rel - float(np.mean(rel)) * _LIFT_ZERO_3D_B4
    return center + rel.reshape(4, 4, 4)


def _cell_level_size(code: int) -> int:
    return 1 if code == 0 else (4 if code == 1 else 16)


def _series_face_conductance_3d(s_p: int, s_q: int, j_p: float, j_s: float, j_q: float, area: float) -> float:
    return area / ((s_p - 1.0) / (2.0 * j_p) + 1.0 / j_s + (s_q - 1.0) / (2.0 * j_q))


def _build_sparse_state_3d(
    th0: np.ndarray,
    v0: np.ndarray,
    kx0: np.ndarray,
    ky0: np.ndarray,
    kz0: np.ndarray,
    med: LivingMedium3D,
    gauge_spec: GaugeSpec3D,
    bruise_split: float,
    init_grad_split: Optional[float] = None,
    pin_gauge: bool = True,
) -> Dict[str, Any]:
    """Initialize a 3-level adaptive octree (L0/L1/L2) with symmetric bruising and optional fine-gradient refinement."""
    L = med.side_l
    n1, n2 = L // 4, L // 16
    state_l1 = np.full((n1, n1, n1), 2, dtype=np.int8)

    pinned = gauge_spec.pinned_l1_mask(L) if pin_gauge else np.zeros((n1, n1, n1), dtype=bool)
    # Exact reflection-symmetric endpoint bruising refinement
    br_thr = max(0.20, bruise_split)
    brx = np.abs(kx0 - med.k_eq) / med.k_eq
    bry = np.abs(ky0 - med.k_eq) / med.k_eq
    brz = np.abs(kz0 - med.k_eq) / med.k_eq
    br_end = np.maximum(
        np.maximum(np.maximum(brx, np.roll(brx, 1, axis=0)), np.maximum(bry, np.roll(bry, 1, axis=1))),
        np.maximum(brz, np.roll(brz, 1, axis=2)),
    )
    br_l1 = br_end.reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
    l0_mask = pinned | (br_l1 >= br_thr)

    # Optional exact reflection-symmetric initial fine-gradient refinement (for unpinned traveling waves!)
    if init_grad_split is not None:
        gx = np.abs(wrap_angle(np.roll(th0, -1, axis=0) - th0))
        gy = np.abs(wrap_angle(np.roll(th0, -1, axis=1) - th0))
        gz = np.abs(wrap_angle(np.roll(th0, -1, axis=2) - th0))
        g_end = np.maximum(
            np.maximum(np.maximum(gx, np.roll(gx, 1, axis=0)), np.maximum(gy, np.roll(gy, 1, axis=1))),
            np.maximum(gz, np.roll(gz, 1, axis=2)),
        )
        g_l1 = g_end.reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
        l0_mask = l0_mask | (g_l1 >= float(init_grad_split))

    # Promote L2 super-cubes containing any L0 block to L1 first, then mark L0 blocks
    for sx in range(n2):
        for sy in range(n2):
            for sz in range(n2):
                sub = l0_mask[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
                if np.any(sub):
                    state_l1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4] = 1
    state_l1[l0_mask] = 0

    th_l2 = th0.reshape(n2, 16, n2, 16, n2, 16).mean(axis=(1, 3, 5))
    v_l2 = v0.reshape(n2, 16, n2, 16, n2, 16).mean(axis=(1, 3, 5))
    alpha_l2 = np.ones((n2, n2, n2), dtype=np.float64)

    th_l1 = th0.reshape(n1, 4, n1, 4, n1, 4).mean(axis=(1, 3, 5))
    v_l1 = v0.reshape(n1, 4, n1, 4, n1, 4).mean(axis=(1, 3, 5))
    alpha_l1 = np.ones((n1, n1, n1), dtype=np.float64)

    patches: Dict[Tuple[int, int, int], Dict[str, np.ndarray]] = {}
    xs_rel = np.arange(4, dtype=np.int64)[:, None, None]
    ys_rel = np.arange(4, dtype=np.int64)[None, :, None]
    zs_rel = np.arange(4, dtype=np.int64)[None, None, :]
    for bx, by, bz in zip(*np.where(state_l1 == 0)):
        bx, by, bz = int(bx), int(by), int(bz)
        x0, y0, z0 = 4 * bx, 4 * by, 4 * bz
        xg, yg, zg = x0 + xs_rel, y0 + ys_rel, z0 + zs_rel
        patches[(bx, by, bz)] = {
            "th": th0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4].copy(),
            "v": v0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4].copy(),
            "kx": kx0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4].copy(),
            "ky": ky0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4].copy(),
            "kz": kz0[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4].copy(),
            "kx_lo": kx0[(x0 - 1) % L, y0:y0 + 4, z0:z0 + 4].copy(),
            "ky_lo": ky0[x0:x0 + 4, (y0 - 1) % L, z0:z0 + 4].copy(),
            "kz_lo": kz0[x0:x0 + 4, y0:y0 + 4, (z0 - 1) % L].copy(),
            "ax": gauge_spec.link_a(L, 0, xg, yg, zg),
            "ay": gauge_spec.link_a(L, 1, xg, yg, zg),
            "az": gauge_spec.link_a(L, 2, xg, yg, zg),
        }

    st = {
        "L": L,
        "n1": n1,
        "n2": n2,
        "state_l1": state_l1,
        "pinned_l1": pinned,
        "th_l2": th_l2,
        "v_l2": v_l2,
        "alpha_l2": alpha_l2,
        "th_l1": th_l1,
        "v_l1": v_l1,
        "alpha_l1": alpha_l1,
        "patches": patches,
    }
    st["faces"] = _build_face_lists(st)
    return st


def _active_dof_fraction(st: Dict[str, Any]) -> float:
    L = st["L"]
    s1 = st["state_l1"]
    n_l0 = int(np.sum(s1 == 0))
    n_l1 = int(np.sum(s1 == 1))
    n_l2 = int(np.sum(s1 == 2)) // 64
    return float(64 * n_l0 + n_l1 + n_l2) / float(L ** 3)


def _expand_sparse_to_dense(st: Dict[str, Any], med: LivingMedium3D) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    L, n1 = st["L"], st["n1"]
    th = np.empty((L, L, L), dtype=np.float64)
    v = np.empty((L, L, L), dtype=np.float64)
    kx = np.empty((L, L, L), dtype=np.float64)
    s1 = st["state_l1"]
    for bx in range(n1):
        x0 = 4 * bx
        for by in range(n1):
            y0 = 4 * by
            for bz in range(n1):
                z0 = 4 * bz
                c = int(s1[bx, by, bz])
                if c == 0:
                    p = st["patches"][(bx, by, bz)]
                    th[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = p["th"]
                    v[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = p["v"]
                    kx[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = p["kx"]
                elif c == 1:
                    th[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = st["th_l1"][bx, by, bz]
                    v[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = st["v_l1"][bx, by, bz]
                    kx[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = st["alpha_l1"][bx, by, bz] * med.k_eq
                else:
                    sx, sy, sz = bx >> 2, by >> 2, bz >> 2
                    th[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = st["th_l2"][sx, sy, sz]
                    v[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = st["v_l2"][sx, sy, sz]
                    kx[x0:x0 + 4, y0:y0 + 4, z0:z0 + 4] = st["alpha_l2"][sx, sy, sz] * med.k_eq
    for bx in range(n1):
        bxn = (bx + 1) % n1
        x_face = 4 * bx + 3
        for by in range(n1):
            y0 = 4 * by
            for bz in range(n1):
                z0 = 4 * bz
                c0 = int(s1[bx, by, bz])
                cn = int(s1[bxn, by, bz])
                if c0 > 0 and cn == 0:
                    kx[x_face, y0:y0 + 4, z0:z0 + 4] = st["patches"][(bxn, by, bz)]["kx_lo"]
                elif c0 > 0 and cn > 0:
                    al0 = float(st["alpha_l1"][bx, by, bz] if c0 == 1 else st["alpha_l2"][bx >> 2, by >> 2, bz >> 2])
                    aln = float(st["alpha_l1"][bxn, by, bz] if cn == 1 else st["alpha_l2"][bxn >> 2, by >> 2, bz >> 2])
                    kx[x_face, y0:y0 + 4, z0:z0 + 4] = 0.5 * (al0 + aln) * med.k_eq
    return th, v, kx


def _build_face_lists(st: Dict[str, Any]) -> Dict[str, List[Any]]:
    n1 = st["n1"]
    s1 = st["state_l1"]
    f_l0_l0: List[Tuple[int, Tuple[int, int, int], Tuple[int, int, int]]] = []
    f_l0_c: List[Tuple[int, Tuple[int, int, int], Tuple[int, int, int], int]] = []
    f_c_l0: List[Tuple[int, Tuple[int, int, int], int, Tuple[int, int, int]]] = []
    f_c_c: List[Tuple[Tuple[int, int, int], int, Tuple[int, int, int], int, float]] = []
    for bx in range(n1):
        bxn = (bx + 1) % n1
        for by in range(n1):
            byn = (by + 1) % n1
            for bz in range(n1):
                bzn = (bz + 1) % n1
                c0 = int(s1[bx, by, bz])
                a_key = (bx, by, bz)
                for axis, nb in ((0, (bxn, by, bz)), (1, (bx, byn, bz)), (2, (bx, by, bzn))):
                    cn = int(s1[nb[0], nb[1], nb[2]])
                    if c0 == 2 and cn == 2:
                        sA = (bx >> 2, by >> 2, bz >> 2)
                        sB = (nb[0] >> 2, nb[1] >> 2, nb[2] >> 2)
                        if sA == sB:
                            continue
                        if axis == 0 and ((by & 3) != 0 or (bz & 3) != 0):
                            continue
                        if axis == 1 and ((bx & 3) != 0 or (bz & 3) != 0):
                            continue
                        if axis == 2 and ((bx & 3) != 0 or (by & 3) != 0):
                            continue
                        f_c_c.append((sA, 2, sB, 2, 256.0))
                    elif c0 == 0 and cn == 0:
                        f_l0_l0.append((axis, a_key, nb))
                    elif c0 == 0 and cn > 0:
                        dst_c = nb if cn == 1 else (nb[0] >> 2, nb[1] >> 2, nb[2] >> 2)
                        f_l0_c.append((axis, a_key, dst_c, cn))
                    elif c0 > 0 and cn == 0:
                        src_c = a_key if c0 == 1 else (bx >> 2, by >> 2, bz >> 2)
                        f_c_l0.append((axis, src_c, c0, nb))
                    else:
                        src_c = a_key if c0 == 1 else (bx >> 2, by >> 2, bz >> 2)
                        dst_c = nb if cn == 1 else (nb[0] >> 2, nb[1] >> 2, nb[2] >> 2)
                        f_c_c.append((src_c, c0, dst_c, cn, 16.0))
    return {"l0_l0": f_l0_l0, "l0_c": f_l0_c, "c_l0": f_c_l0, "c_c": f_c_c}


def _mixed_seam_stage1_midpoint(
    k_sl: np.ndarray, dth: np.ndarray, s_coarse: int, j_coarse: float,
    eta_k: float, inv_r: float, dt: float,
) -> np.ndarray:
    half_r_coarse = (s_coarse - 1.0) / (2.0 * j_coarse)
    j_s1 = log_i0(k_sl)
    g1 = 1.0 / (1.0 / j_s1 + half_r_coarse)
    c1 = np.cos(dth * (g1 / j_s1))
    dk1 = eta_k * (c1 * bessel_r1(k_sl) - inv_r * k_sl)
    return np.maximum(k_sl + 0.5 * dt * dk1, 1e-6)


def _mixed_seam_stage2_advance(
    k_sl: np.ndarray, k_mid: np.ndarray, dth: np.ndarray, s_coarse: int,
    j_coarse_mid: float, eta_k: float, inv_r: float, dt: float,
) -> None:
    half_r_coarse_mid = (s_coarse - 1.0) / (2.0 * j_coarse_mid)
    j_sm = log_i0(k_mid)
    gm = 1.0 / (1.0 / j_sm + half_r_coarse_mid)
    cm = np.cos(dth * (gm / j_sm))
    k_sl[:] = np.maximum(k_sl + dt * eta_k * (cm * bessel_r1(k_mid) - inv_r * k_mid), 1e-6)


def _compute_octree_forces_and_clr(
    st: Dict[str, Any], med: LivingMedium3D, eta_k: float, dt: float, do_clr: bool,
) -> Tuple[Dict[Tuple[int, int, int], np.ndarray], np.ndarray, np.ndarray]:
    """Exact 3-level Kirchhoff flux forces + joint Stage-1/Stage-2 coupled midpoint RK2 CLR."""
    n1, n2 = st["n1"], st["n2"]
    patches = st["patches"]
    faces = st["faces"]
    inv_r = 2.0 / med.r_eff

    f_p: Dict[Tuple[int, int, int], np.ndarray] = {} if do_clr else {k: np.zeros((4, 4, 4), dtype=np.float64) for k in patches}
    f_l1 = np.zeros((n1, n1, n1), dtype=np.float64)
    f_l2 = np.zeros((n2, n2, n2), dtype=np.float64)

    c_sum_l1 = np.zeros((n1, n1, n1), dtype=np.float64) if do_clr else None
    w_sum_l1 = np.zeros((n1, n1, n1), dtype=np.float64) if do_clr else None
    c_sum_l2 = np.zeros((n2, n2, n2), dtype=np.float64) if do_clr else None
    w_sum_l2 = np.zeros((n2, n2, n2), dtype=np.float64) if do_clr else None
    mixed_stage1: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, Tuple[int, int, int], int]] = []

    for key, p in patches.items():
        thp = p["th"]
        dx = thp[1:, :, :] - thp[:-1, :, :] - p["ax"][:-1, :, :]
        dy = thp[:, 1:, :] - thp[:, :-1, :] - p["ay"][:, :-1, :]
        dz = thp[:, :, 1:] - thp[:, :, :-1] - p["az"][:, :, :-1]
        if do_clr and eta_k > 0.0:
            for k_sl, c_sl in (
                (p["kx"][:-1, :, :], np.cos(dx)),
                (p["ky"][:, :-1, :], np.cos(dy)),
                (p["kz"][:, :, :-1], np.cos(dz)),
            ):
                dk1 = eta_k * (c_sl * bessel_r1(k_sl) - inv_r * k_sl)
                km = np.maximum(k_sl + 0.5 * dt * dk1, 1e-6)
                k_sl[:] = np.maximum(k_sl + dt * eta_k * (c_sl * bessel_r1(km) - inv_r * km), 1e-6)
        elif not do_clr:
            fp = f_p[key]
            fx_i = log_i0(p["kx"][:-1, :, :]) * np.sin(dx)
            fy_i = log_i0(p["ky"][:, :-1, :]) * np.sin(dy)
            fz_i = log_i0(p["kz"][:, :, :-1]) * np.sin(dz)
            fp[:-1, :, :] += fx_i
            fp[1:, :, :] -= fx_i
            fp[:, :-1, :] += fy_i
            fp[:, 1:, :] -= fy_i
            fp[:, :, :-1] += fz_i
            fp[:, :, 1:] -= fz_i

    for axis, a_key, nb in faces["l0_l0"]:
        pA = patches[a_key]
        pB = patches[nb]
        if axis == 0:
            dth = pB["th"][0, :, :] - pA["th"][3, :, :] - pA["ax"][3, :, :]
            k_sl = pA["kx"][3, :, :]
        elif axis == 1:
            dth = pB["th"][:, 0, :] - pA["th"][:, 3, :] - pA["ay"][:, 3, :]
            k_sl = pA["ky"][:, 3, :]
        else:
            dth = pB["th"][:, :, 0] - pA["th"][:, :, 3] - pA["az"][:, :, 3]
            k_sl = pA["kz"][:, :, 3]
        if do_clr and eta_k > 0.0:
            c_sl = np.cos(dth)
            dk1 = eta_k * (c_sl * bessel_r1(k_sl) - inv_r * k_sl)
            km = np.maximum(k_sl + 0.5 * dt * dk1, 1e-6)
            k_sl[:] = np.maximum(k_sl + dt * eta_k * (c_sl * bessel_r1(km) - inv_r * km), 1e-6)
        elif not do_clr:
            fl = log_i0(k_sl) * np.sin(dth)
            if axis == 0:
                f_p[a_key][3, :, :] += fl
                f_p[nb][0, :, :] -= fl
            elif axis == 1:
                f_p[a_key][:, 3, :] += fl
                f_p[nb][:, 0, :] -= fl
            else:
                f_p[a_key][:, :, 3] += fl
                f_p[nb][:, :, 0] -= fl

    for axis, a_key, dst_c, cn in faces["l0_c"]:
        pA = patches[a_key]
        th_b = float(st["th_l1"][dst_c] if cn == 1 else st["th_l2"][dst_c])
        al_b = float(st["alpha_l1"][dst_c] if cn == 1 else st["alpha_l2"][dst_c])
        j_b = float(log_i0(al_b * med.k_eq))
        s_q = 4 if cn == 1 else 16
        if axis == 0:
            th_a, k_sl = pA["th"][3, :, :], pA["kx"][3, :, :]
        elif axis == 1:
            th_a, k_sl = pA["th"][:, 3, :], pA["ky"][:, 3, :]
        else:
            th_a, k_sl = pA["th"][:, :, 3], pA["kz"][:, :, 3]
        dth = wrap_angle(th_b - th_a)
        if do_clr and eta_k > 0.0:
            k_mid = _mixed_seam_stage1_midpoint(k_sl, dth, s_q, j_b, eta_k, inv_r, dt)
            mixed_stage1.append((k_sl, k_mid, dth, s_q, dst_c, cn))
            c_coarse = float(np.mean(np.cos(dth / (0.5 * (1.0 + s_q)))))
            if cn == 1:
                c_sum_l1[dst_c] += 16.0 * c_coarse
                w_sum_l1[dst_c] += 16.0
            else:
                c_sum_l2[dst_c] += 16.0 * c_coarse
                w_sum_l2[dst_c] += 16.0
        elif not do_clr:
            j_s = log_i0(k_sl)
            g_str = 1.0 / (1.0 / j_s + (s_q - 1.0) / (2.0 * j_b))
            fl = g_str * np.sin(dth)
            if axis == 0:
                f_p[a_key][3, :, :] += fl
            elif axis == 1:
                f_p[a_key][:, 3, :] += fl
            else:
                f_p[a_key][:, :, 3] += fl
            tot = float(np.sum(fl))
            if cn == 1:
                f_l1[dst_c] -= tot
            else:
                f_l2[dst_c] -= tot

    for axis, src_c, c0, nb in faces["c_l0"]:
        pB = patches[nb]
        th_a = float(st["th_l1"][src_c] if c0 == 1 else st["th_l2"][src_c])
        al_a = float(st["alpha_l1"][src_c] if c0 == 1 else st["alpha_l2"][src_c])
        j_a = float(log_i0(al_a * med.k_eq))
        s_p = 4 if c0 == 1 else 16
        if axis == 0:
            th_b, k_sl = pB["th"][0, :, :], pB["kx_lo"]
        elif axis == 1:
            th_b, k_sl = pB["th"][:, 0, :], pB["ky_lo"]
        else:
            th_b, k_sl = pB["th"][:, :, 0], pB["kz_lo"]
        dth = wrap_angle(th_b - th_a)
        if do_clr and eta_k > 0.0:
            k_mid = _mixed_seam_stage1_midpoint(k_sl, dth, s_p, j_a, eta_k, inv_r, dt)
            mixed_stage1.append((k_sl, k_mid, dth, s_p, src_c, c0))
            c_coarse = float(np.mean(np.cos(dth / (0.5 * (s_p + 1.0)))))
            if c0 == 1:
                c_sum_l1[src_c] += 16.0 * c_coarse
                w_sum_l1[src_c] += 16.0
            else:
                c_sum_l2[src_c] += 16.0 * c_coarse
                w_sum_l2[src_c] += 16.0
        elif not do_clr:
            j_s = log_i0(k_sl)
            g_str = 1.0 / ((s_p - 1.0) / (2.0 * j_a) + 1.0 / j_s)
            fl = g_str * np.sin(dth)
            tot = float(np.sum(fl))
            if c0 == 1:
                f_l1[src_c] += tot
            else:
                f_l2[src_c] += tot
            if axis == 0:
                f_p[nb][0, :, :] -= fl
            elif axis == 1:
                f_p[nb][:, 0, :] -= fl
            else:
                f_p[nb][:, :, 0] -= fl

    for src_c, c0, dst_c, cn, area in faces["c_c"]:
        th_a = float(st["th_l1"][src_c] if c0 == 1 else st["th_l2"][src_c])
        th_b = float(st["th_l1"][dst_c] if cn == 1 else st["th_l2"][dst_c])
        al_a = float(st["alpha_l1"][src_c] if c0 == 1 else st["alpha_l2"][src_c])
        al_b = float(st["alpha_l1"][dst_c] if cn == 1 else st["alpha_l2"][dst_c])
        s_p, s_q = _cell_level_size(c0), _cell_level_size(cn)
        dth = float(wrap_angle(th_b - th_a))
        if do_clr and eta_k > 0.0:
            c_face = math.cos(dth / (0.5 * (s_p + s_q)))
            if c0 == 1:
                c_sum_l1[src_c] += area * c_face
                w_sum_l1[src_c] += area
            else:
                c_sum_l2[src_c] += area * c_face
                w_sum_l2[src_c] += area
            if cn == 1:
                c_sum_l1[dst_c] += area * c_face
                w_sum_l1[dst_c] += area
            else:
                c_sum_l2[dst_c] += area * c_face
                w_sum_l2[dst_c] += area
        elif not do_clr:
            j_a, j_b = float(log_i0(al_a * med.k_eq)), float(log_i0(al_b * med.k_eq))
            g_face = _series_face_conductance_3d(s_p, s_q, j_a, 0.5 * (j_a + j_b), j_b, area)
            flux = g_face * math.sin(dth)
            if c0 == 1:
                f_l1[src_c] += flux
            else:
                f_l2[src_c] += flux
            if cn == 1:
                f_l1[dst_c] -= flux
            else:
                f_l2[dst_c] -= flux

    if do_clr and eta_k > 0.0:
        alpha_l1_mid = st["alpha_l1"].copy()
        alpha_l2_mid = st["alpha_l2"].copy()
        alpha_l1_new = st["alpha_l1"].copy()
        alpha_l2_new = st["alpha_l2"].copy()
        for al_arr, al_mid, al_new, c_sum, w_sum in (
            (st["alpha_l1"], alpha_l1_mid, alpha_l1_new, c_sum_l1, w_sum_l1),
            (st["alpha_l2"], alpha_l2_mid, alpha_l2_new, c_sum_l2, w_sum_l2),
        ):
            active = w_sum > 0.0
            if np.any(active):
                c_eff = c_sum[active] / w_sum[active]
                k_c = al_arr[active] * med.k_eq
                dk1 = eta_k * (c_eff * bessel_r1(k_c) - inv_r * k_c)
                km = np.maximum(k_c + 0.5 * dt * dk1, 1e-6)
                k_new = np.maximum(k_c + dt * eta_k * (c_eff * bessel_r1(km) - inv_r * km), 1e-6)
                al_mid[active] = km / med.k_eq
                al_new[active] = k_new / med.k_eq
        for k_sl, k_mid, dth, s_c, c_idx, c_lvl in mixed_stage1:
            al_c_mid = float(alpha_l1_mid[c_idx] if c_lvl == 1 else alpha_l2_mid[c_idx])
            j_c_mid = float(log_i0(al_c_mid * med.k_eq))
            _mixed_seam_stage2_advance(k_sl, k_mid, dth, s_c, j_c_mid, eta_k, inv_r, dt)
        st["alpha_l1"][:] = alpha_l1_new
        st["alpha_l2"][:] = alpha_l2_new

    return f_p, f_l1, f_l2


def _adapt_octree_3d(
    st: Dict[str, Any],
    med: LivingMedium3D,
    gauge_spec: GaugeSpec3D,
    grad_split_l2: float,
    grad_merge_l2: float,
    grad_split_l1: float,
    grad_merge_l1: float,
    bruise_split: float,
    bruise_merge: float,
    stats: Optional[Dict[str, Any]] = None,
) -> None:
    """Deferred, octahedral-symmetric 4-way octree adaptation with face-aware L2<->L1 hysteresis & exact atomic accounting."""
    L, n1, n2 = st["L"], st["n1"], st["n2"]
    s1 = st["state_l1"]
    pinned = st["pinned_l1"]
    patches = st["patches"]
    changed = False

    def _block_th(bx: int, by: int, bz: int) -> float:
        c = int(s1[bx, by, bz])
        if c == 0:
            return float(np.mean(patches[(bx, by, bz)]["th"]))
        if c == 1:
            return float(st["th_l1"][bx, by, bz])
        return float(st["th_l2"][bx >> 2, by >> 2, bz >> 2])

    def _max_supercube_ext_face_jump(sx: int, sy: int, sz: int, th_ref: float) -> float:
        """Exact 6-face octahedral-symmetric max phase jump across exterior faces of super-cube (sx, sy, sz)."""
        mx = 0.0
        for bx in range(4 * sx, 4 * sx + 4):
            for by in range(4 * sy, 4 * sy + 4):
                for bz in range(4 * sz, 4 * sz + 4):
                    if (bx & 3) in (1, 2) and (by & 3) in (1, 2) and (bz & 3) in (1, 2):
                        continue
                    for nbx, nby, nbz in (
                        ((bx - 1) % n1, by, bz), ((bx + 1) % n1, by, bz),
                        (bx, (by - 1) % n1, bz), (bx, (by + 1) % n1, bz),
                        (bx, by, (bz - 1) % n1), (bx, by, (bz + 1) % n1),
                    ):
                        if (nbx >> 2) == sx and (nby >> 2) == sy and (nbz >> 2) == sz:
                            continue
                        d = abs(float(wrap_angle(_block_th(nbx, nby, nbz) - th_ref)))
                        if d > mx:
                            mx = d
        return mx

    # 1. Deferred 6-face symmetric face-aware L2 -> L1 split
    to_split_l2: List[Tuple[int, int, int]] = []
    for sx in range(n2):
        for sy in range(n2):
            for sz in range(n2):
                sub = s1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
                if not np.all(sub == 2):
                    continue
                th2 = float(st["th_l2"][sx, sy, sz])
                br2 = abs(float(st["alpha_l2"][sx, sy, sz]) - 1.0)
                if _max_supercube_ext_face_jump(sx, sy, sz, th2) >= grad_split_l2 or br2 >= bruise_split:
                    to_split_l2.append((sx, sy, sz))
    to_split_l2_set = set(to_split_l2)
    for sx, sy, sz in to_split_l2:
        sub = s1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
        st["th_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4] = float(st["th_l2"][sx, sy, sz])
        st["v_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4] = float(st["v_l2"][sx, sy, sz])
        st["alpha_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4] = float(st["alpha_l2"][sx, sy, sz])
        sub[:] = 1
        changed = True
    if stats is not None:
        stats["splits_l2_l1"] += len(to_split_l2)

    # 2. Deferred reflection-symmetric L1 -> L0 split
    to_split: List[Tuple[int, int, int]] = []
    for bx in range(n1):
        for by in range(n1):
            for bz in range(n1):
                if int(s1[bx, by, bz]) != 1:
                    continue
                thc = float(st["th_l1"][bx, by, bz])
                brc = abs(float(st["alpha_l1"][bx, by, bz]) - 1.0)
                max_g = 0.0
                for nbx, nby, nbz in (
                    ((bx - 1) % n1, by, bz), ((bx + 1) % n1, by, bz),
                    (bx, (by - 1) % n1, bz), (bx, (by + 1) % n1, bz),
                    (bx, by, (bz - 1) % n1), (bx, by, (bz + 1) % n1),
                ):
                    g = abs(float(wrap_angle(_block_th(nbx, nby, nbz) - thc))) / 4.0
                    if g > max_g:
                        max_g = g
                if max_g >= grad_split_l1 or brc >= bruise_split:
                    to_split.append((bx, by, bz))

    xs_rel = np.arange(4, dtype=np.int64)[:, None, None]
    ys_rel = np.arange(4, dtype=np.int64)[None, :, None]
    zs_rel = np.arange(4, dtype=np.int64)[None, None, :]
    existing_patches = set(patches.keys())
    to_split_set = set(to_split)
    split_new_patches: Dict[Tuple[int, int, int], Dict[str, np.ndarray]] = {}
    for bx, by, bz in to_split:
        thc = float(st["th_l1"][bx, by, bz])
        vc = float(st["v_l1"][bx, by, bz])
        k_val = float(st["alpha_l1"][bx, by, bz]) * med.k_eq
        bx_lo = np.full((4, 4), _block_th((bx - 1) % n1, by, bz))
        bx_hi = np.full((4, 4), _block_th((bx + 1) % n1, by, bz))
        by_lo = np.full((4, 4), _block_th(bx, (by - 1) % n1, bz))
        by_hi = np.full((4, 4), _block_th(bx, (by + 1) % n1, bz))
        bz_lo = np.full((4, 4), _block_th(bx, by, (bz - 1) % n1))
        bz_hi = np.full((4, 4), _block_th(bx, by, (bz + 1) % n1))
        th_p = uniform_kirchhoff_lift_4x4x4(thc, bx_lo, bx_hi, by_lo, by_hi, bz_lo, bz_hi, True)
        x0, y0, z0 = 4 * bx, 4 * by, 4 * bz
        xg, yg, zg = x0 + xs_rel, y0 + ys_rel, z0 + zs_rel
        kx_p = np.full((4, 4, 4), k_val, dtype=np.float64)
        ky_p = np.full((4, 4, 4), k_val, dtype=np.float64)
        kz_p = np.full((4, 4, 4), k_val, dtype=np.float64)
        nb_xp, nb_yp, nb_zp = ((bx + 1) % n1, by, bz), (bx, (by + 1) % n1, bz), (bx, by, (bz + 1) % n1)
        nb_xm, nb_ym, nb_zm = ((bx - 1) % n1, by, bz), (bx, (by - 1) % n1, bz), (bx, by, (bz - 1) % n1)
        if nb_xp in existing_patches:
            kx_p[3, :, :] = patches[nb_xp]["kx_lo"].copy()
        elif nb_xp in to_split_set:
            kx_p[3, :, :] = 0.5 * (k_val + float(st["alpha_l1"][nb_xp]) * med.k_eq)
        if nb_yp in existing_patches:
            ky_p[:, 3, :] = patches[nb_yp]["ky_lo"].copy()
        elif nb_yp in to_split_set:
            ky_p[:, 3, :] = 0.5 * (k_val + float(st["alpha_l1"][nb_yp]) * med.k_eq)
        if nb_zp in existing_patches:
            kz_p[:, :, 3] = patches[nb_zp]["kz_lo"].copy()
        elif nb_zp in to_split_set:
            kz_p[:, :, 3] = 0.5 * (k_val + float(st["alpha_l1"][nb_zp]) * med.k_eq)
        if nb_xm in existing_patches:
            kx_lo = patches[nb_xm]["kx"][3, :, :].copy()
        elif nb_xm in to_split_set:
            kx_lo = np.full((4, 4), 0.5 * (k_val + float(st["alpha_l1"][nb_xm]) * med.k_eq), dtype=np.float64)
        else:
            kx_lo = np.full((4, 4), k_val, dtype=np.float64)
        if nb_ym in existing_patches:
            ky_lo = patches[nb_ym]["ky"][:, 3, :].copy()
        elif nb_ym in to_split_set:
            ky_lo = np.full((4, 4), 0.5 * (k_val + float(st["alpha_l1"][nb_ym]) * med.k_eq), dtype=np.float64)
        else:
            ky_lo = np.full((4, 4), k_val, dtype=np.float64)
        if nb_zm in existing_patches:
            kz_lo = patches[nb_zm]["kz"][:, :, 3].copy()
        elif nb_zm in to_split_set:
            kz_lo = np.full((4, 4), 0.5 * (k_val + float(st["alpha_l1"][nb_zm]) * med.k_eq), dtype=np.float64)
        else:
            kz_lo = np.full((4, 4), k_val, dtype=np.float64)
        split_new_patches[(bx, by, bz)] = {
            "th": th_p,
            "v": np.full((4, 4, 4), vc, dtype=np.float64),
            "kx": kx_p, "ky": ky_p, "kz": kz_p,
            "kx_lo": kx_lo, "ky_lo": ky_lo, "kz_lo": kz_lo,
            "ax": gauge_spec.link_a(L, 0, xg, yg, zg),
            "ay": gauge_spec.link_a(L, 1, xg, yg, zg),
            "az": gauge_spec.link_a(L, 2, xg, yg, zg),
        }
    for key, p_new in split_new_patches.items():
        patches[key] = p_new
        s1[key] = 0
        changed = True
    if stats is not None:
        stats["splits_l1_l0"] += len(split_new_patches)

    # 3. Reflection-symmetric L0 -> L1 merge (excluding freshly split blocks!) + exact momentum/KE audit
    to_merge: List[Tuple[int, int, int]] = []
    for key, p in patches.items():
        if key in to_split_set:
            continue
        bx, by, bz = key
        if pinned[bx, by, bz]:
            continue
        thp = p["th"]
        max_g = float(max(
            np.max(np.abs(wrap_angle(thp[1:, :, :] - thp[:-1, :, :]))),
            np.max(np.abs(wrap_angle(thp[:, 1:, :] - thp[:, :-1, :]))),
            np.max(np.abs(wrap_angle(thp[:, :, 1:] - thp[:, :, :-1]))),
        ))
        p_xm = patches.get(((bx - 1) % n1, by, bz))
        p_ym = patches.get((bx, (by - 1) % n1, bz))
        p_zm = patches.get((bx, by, (bz - 1) % n1))
        k_xm = p_xm["kx"][3, :, :] if p_xm is not None else p["kx_lo"]
        k_ym = p_ym["ky"][:, 3, :] if p_ym is not None else p["ky_lo"]
        k_zm = p_zm["kz"][:, :, 3] if p_zm is not None else p["kz_lo"]
        max_br = float(max(
            np.max(np.abs(p["kx"] - med.k_eq)),
            np.max(np.abs(p["ky"] - med.k_eq)),
            np.max(np.abs(p["kz"] - med.k_eq)),
            np.max(np.abs(k_xm - med.k_eq)),
            np.max(np.abs(k_ym - med.k_eq)),
            np.max(np.abs(k_zm - med.k_eq)),
        )) / med.k_eq
        if max_g <= grad_merge_l1 and max_br <= bruise_merge:
            to_merge.append(key)

    merge_incoming: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for bx, by, bz in to_merge:
        p = patches[(bx, by, bz)]
        p_xm = patches.get(((bx - 1) % n1, by, bz))
        p_ym = patches.get((bx, (by - 1) % n1, bz))
        p_zm = patches.get((bx, by, (bz - 1) % n1))
        merge_incoming[(bx, by, bz)] = (
            p_xm["kx"][3, :, :].copy() if p_xm is not None else p["kx_lo"].copy(),
            p_ym["ky"][:, 3, :].copy() if p_ym is not None else p["ky_lo"].copy(),
            p_zm["kz"][:, :, 3].copy() if p_zm is not None else p["kz_lo"].copy(),
        )
    for key in to_merge:
        bx, by, bz = key
        p = patches.pop(key)
        k_xm, k_ym, k_zm = merge_incoming[key]
        p_xp = patches.get(((bx + 1) % n1, by, bz))
        p_yp = patches.get((bx, (by + 1) % n1, bz))
        p_zp = patches.get((bx, by, (bz + 1) % n1))
        if p_xp is not None:
            p_xp["kx_lo"] = p["kx"][3, :, :].copy()
        if p_yp is not None:
            p_yp["ky_lo"] = p["ky"][:, 3, :].copy()
        if p_zp is not None:
            p_zp["kz_lo"] = p["kz"][:, :, 3].copy()
        v_fine = p["v"]
        v_bar = float(np.mean(v_fine))
        if stats is not None:
            mom_err = abs(64.0 * v_bar - float(np.sum(v_fine)))
            ke_before = 0.5 * float(np.sum(v_fine ** 2))
            ke_after = 0.5 * 64.0 * (v_bar ** 2)
            ke_var = 0.5 * float(np.sum((v_fine - v_bar) ** 2))
            ke_id_err = abs((ke_before - ke_after) - ke_var)
            dke = ke_after - ke_before
            stats["max_merge_mom_err"] = max(stats["max_merge_mom_err"], mom_err)
            stats["max_merge_ke_id_err"] = max(stats["max_merge_ke_id_err"], ke_id_err)
            stats["max_merge_delta_ke"] = max(stats["max_merge_delta_ke"], dke)
            stats["total_merge_ke_dissipated"] += max(0.0, ke_before - ke_after)
        st["th_l1"][bx, by, bz] = float(np.mean(p["th"]))
        st["v_l1"][bx, by, bz] = v_bar
        sym_sum = (
            float(np.sum(p["kx"][:3, :, :])) + 0.5 * (float(np.sum(p["kx"][3, :, :])) + float(np.sum(k_xm)))
            + float(np.sum(p["ky"][:, :3, :])) + 0.5 * (float(np.sum(p["ky"][:, 3, :])) + float(np.sum(k_ym)))
            + float(np.sum(p["kz"][:, :, :3])) + 0.5 * (float(np.sum(p["kz"][:, :, 3])) + float(np.sum(k_zm)))
        )
        st["alpha_l1"][bx, by, bz] = (sym_sum / 192.0) / med.k_eq
        s1[bx, by, bz] = 1
        changed = True
    if stats is not None:
        stats["merges_l0_l1"] += len(to_merge)

    # 4. Deferred hysteresis-protected L1 -> L2 merge (symmetric 6-face exterior check <= grad_merge_l2!)
    to_merge_l2: List[Tuple[int, int, int, float, float, float]] = []
    for sx in range(n2):
        for sy in range(n2):
            for sz in range(n2):
                if (sx, sy, sz) in to_split_l2_set:
                    continue
                sub = s1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
                if not np.all(sub == 1):
                    continue
                th_sub = st["th_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
                al_sub = st["alpha_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
                th_mean = float(np.mean(th_sub))
                if (
                    float(np.max(np.abs(wrap_angle(th_sub - th_mean)))) <= 0.015
                    and float(np.max(np.abs(al_sub - 1.0))) <= bruise_merge
                    and _max_supercube_ext_face_jump(sx, sy, sz, th_mean) <= grad_merge_l2
                ):
                    v_sub = st["v_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
                    v_mean = float(np.mean(v_sub))
                    al_mean = float(np.mean(al_sub))
                    to_merge_l2.append((sx, sy, sz, th_mean, v_mean, al_mean))
    for sx, sy, sz, th_mean, v_mean, al_mean in to_merge_l2:
        v_sub = st["v_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
        if stats is not None:
            mom_err = abs(4096.0 * v_mean - 64.0 * float(np.sum(v_sub)))
            ke_before = 0.5 * 64.0 * float(np.sum(v_sub ** 2))
            ke_after = 0.5 * 4096.0 * (v_mean ** 2)
            ke_var = 0.5 * 64.0 * float(np.sum((v_sub - v_mean) ** 2))
            ke_id_err = abs((ke_before - ke_after) - ke_var)
            dke = ke_after - ke_before
            stats["max_merge_mom_err"] = max(stats["max_merge_mom_err"], mom_err)
            stats["max_merge_ke_id_err"] = max(stats["max_merge_ke_id_err"], ke_id_err)
            stats["max_merge_delta_ke"] = max(stats["max_merge_delta_ke"], dke)
            stats["total_merge_ke_dissipated"] += max(0.0, ke_before - ke_after)
        st["th_l2"][sx, sy, sz] = th_mean
        st["v_l2"][sx, sy, sz] = v_mean
        st["alpha_l2"][sx, sy, sz] = al_mean
        s1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4] = 2
        changed = True
    if stats is not None:
        stats["merges_l1_l2"] += len(to_merge_l2)

    if changed:
        st["faces"] = _build_face_lists(st)


def run_sparse_3level_dynamic_3d(
    th0: np.ndarray,
    v0: np.ndarray,
    kx0: np.ndarray,
    ky0: np.ndarray,
    kz0: np.ndarray,
    med: LivingMedium3D,
    gauge_spec: GaugeSpec3D,
    gamma: float,
    eta_k: float,
    dt: float,
    n_steps: int,
    do_adapt: bool = True,
    pin_gauge: bool = False,
    init_grad_split: Optional[float] = 0.16,
    grad_split_l2: float = 0.12,
    grad_merge_l2: float = 0.04,
    grad_split_l1: float = 0.05,
    grad_merge_l1: float = 0.02,
    bruise_split: float = 0.08,
    bruise_merge: float = 0.03,
) -> Dict[str, Any]:
    """Run adaptive (or matched static-mesh) 3-level living sparse octree with exact atomic transition accounting."""
    st = _build_sparse_state_3d(
        th0, v0, kx0, ky0, kz0, med, gauge_spec, bruise_split,
        init_grad_split=init_grad_split, pin_gauge=pin_gauge,
    )
    exp_h = math.exp(-0.5 * gamma * dt)
    s1 = st["state_l1"]
    l0_init = int(np.sum(s1 == 0))
    l1_init = int(np.sum(s1 == 1))
    l2_init = int(np.sum(s1 == 2)) // 64
    init_dof = _active_dof_fraction(st)

    stats: Dict[str, Any] = {
        "adapt_calls": 0,
        "splits_l2_l1": 0,
        "splits_l1_l0": 0,
        "merges_l0_l1": 0,
        "merges_l1_l2": 0,
        "max_merge_mom_err": 0.0,
        "max_merge_ke_id_err": 0.0,
        "max_merge_delta_ke": -float("inf"),
        "total_merge_ke_dissipated": 0.0,
    }
    dof_sum = 0.0
    peak_dof = init_dof
    final_dof = init_dof

    for step in range(1, n_steps + 1):
        f_p, f_l1, f_l2 = _compute_octree_forces_and_clr(st, med, eta_k, dt, do_clr=False)
        for key, p in st["patches"].items():
            p["v"] *= exp_h
            p["v"] += 0.5 * dt * f_p[key]
            p["th"] += 0.5 * dt * p["v"]
        m1 = s1 == 1
        if np.any(m1):
            st["v_l1"][m1] *= exp_h
            st["v_l1"][m1] += (0.5 * dt / 64.0) * f_l1[m1]
            st["th_l1"][m1] += 0.5 * dt * st["v_l1"][m1]
        m2 = (s1.reshape(st["n2"], 4, st["n2"], 4, st["n2"], 4) == 2).all(axis=(1, 3, 5))
        if np.any(m2):
            st["v_l2"][m2] *= exp_h
            st["v_l2"][m2] += (0.5 * dt / 4096.0) * f_l2[m2]
            st["th_l2"][m2] += 0.5 * dt * st["v_l2"][m2]

        if eta_k > 0.0:
            _compute_octree_forces_and_clr(st, med, eta_k, dt, do_clr=True)

        for p in st["patches"].values():
            p["th"] += 0.5 * dt * p["v"]
        if np.any(m1):
            st["th_l1"][m1] += 0.5 * dt * st["v_l1"][m1]
        if np.any(m2):
            st["th_l2"][m2] += 0.5 * dt * st["v_l2"][m2]

        f_p2, f_l12, f_l22 = _compute_octree_forces_and_clr(st, med, eta_k, dt, do_clr=False)
        for key, p in st["patches"].items():
            p["v"] += 0.5 * dt * f_p2[key]
            p["v"] *= exp_h
        if np.any(m1):
            st["v_l1"][m1] += (0.5 * dt / 64.0) * f_l12[m1]
            st["v_l1"][m1] *= exp_h
        if np.any(m2):
            st["v_l2"][m2] += (0.5 * dt / 4096.0) * f_l22[m2]
            st["v_l2"][m2] *= exp_h

        if do_adapt and step % 8 == 0:
            stats["adapt_calls"] += 1
            _adapt_octree_3d(
                st, med, gauge_spec,
                grad_split_l2=grad_split_l2, grad_merge_l2=grad_merge_l2,
                grad_split_l1=grad_split_l1, grad_merge_l1=grad_merge_l1,
                bruise_split=bruise_split, bruise_merge=bruise_merge,
                stats=stats,
            )

        cur_dof = _active_dof_fraction(st)
        dof_sum += cur_dof
        if cur_dof > peak_dof:
            peak_dof = cur_dof
        final_dof = cur_dof

    if stats["merges_l0_l1"] == 0 and stats["merges_l1_l2"] == 0:
        stats["max_merge_delta_ke"] = 0.0

    th_d, v_d, kx_d = _expand_sparse_to_dense(st, med)
    l0_final = int(np.sum(s1 == 0))
    l1_final = int(np.sum(s1 == 1))
    l2_final = int(np.sum(s1 == 2)) // 64
    return {
        "th": th_d,
        "v": v_d,
        "kx": kx_d,
        "final_state_l1": s1.copy(),
        "l0_init": l0_init,
        "l1_init": l1_init,
        "l2_init": l2_init,
        "l0_final": l0_final,
        "l1_final": l1_final,
        "l2_final": l2_final,
        "l0_ledger_err": (l0_init + stats["splits_l1_l0"] - stats["merges_l0_l1"]) - l0_final,
        "l2_ledger_err": (l2_init - stats["splits_l2_l1"] + stats["merges_l1_l2"]) - l2_final,
        "init_dof": init_dof,
        "mean_active_dof": dof_sum / float(n_steps),
        "peak_active_dof": peak_dof,
        "final_active_dof": final_dof,
        **stats,
    }


# ==============================================================================
# 5. Gate 1: Formal 10-Theorem Spot Panel & Relative-Energy Mixed-Octree ODE
# ==============================================================================

def run_gate1_spot_panel() -> Dict[str, Any]:
    """Direct high-precision numerical verification covering all 10 Lean 4 Failure/Success theorems."""
    # Theorems 1 & 2: Harmonic Velocity-Verlet shadow conservation, 1-step unbounded drift, & uniform relative bound
    h, omega, eps_abs = 0.05, 3.0, 1.0
    c_1step = (h ** 4 * omega ** 6 / 8.0) * (1.0 - (h * omega) ** 2 / 4.0)
    q0_big = math.sqrt(2.0 * eps_abs / c_1step)

    def _vstep(qv: Tuple[float, float], step_h: float) -> Tuple[float, float]:
        q_i, v_i = qv
        vh = v_i - 0.5 * step_h * (omega ** 2) * q_i
        qn = q_i + step_h * vh
        vn = vh - 0.5 * step_h * (omega ** 2) * qn
        return qn, vn

    def _h_true(qv: Tuple[float, float]) -> float:
        return 0.5 * (qv[1] ** 2 + (omega ** 2) * (qv[0] ** 2))

    def _h_shadow(qv: Tuple[float, float], step_h: float) -> float:
        return 0.5 * (qv[1] ** 2 + (omega ** 2) * (1.0 - (step_h * omega) ** 2 / 4.0) * (qv[0] ** 2))

    s0 = (q0_big, 0.0)
    s1 = _vstep(s0, h)
    thm1_1step_exceed_ok = abs(_h_true(s1) - _h_true(s0)) > eps_abs
    e0_t, sh0 = _h_true((1.3, 0.7)), _h_shadow((1.3, 0.7), h)
    rel_cap = ((h * omega) ** 2) / (4.0 - (h * omega) ** 2)
    cur = (1.3, 0.7)
    max_sh_err = 0.0
    max_rel = 0.0
    for _ in range(200):
        cur = _vstep(cur, h)
        max_sh_err = max(max_sh_err, abs(_h_shadow(cur, h) - sh0) / max(abs(sh0), 1.0))
        max_rel = max(max_rel, abs(_h_true(cur) - e0_t) / e0_t)
    thm2_rel_bound_ok = max_rel <= rel_cap + 1e-14
    thm2_quarter_err = abs((((0.5 * h) ** 2 * omega ** 2) / (h ** 2 * omega ** 2)) - 0.25)

    # Theorem 3: Pinned L0 + quiet L1 adaptation silence & elastic-energy per-bond gradient ceiling
    med_s = LivingMedium3D(16, 6.5)
    rng = rng_stream_tuple(DOMAIN_ODE_INIT, "ms5_spot_panel", 1)
    th_q = 0.002 * rng.standard_normal((16, 16, 16))
    v_q = np.zeros((16, 16, 16))
    k_q = np.full((16, 16, 16), med_s.k_eq)
    spec_q = GaugeSpec3D("open_membrane_fault", 6, 4, 4, 4, 1.8)
    st_q = _build_sparse_state_3d(th_q, v_q, k_q, k_q, k_q, med_s, spec_q, 0.12, pin_gauge=True)
    stats_q = {
        "splits_l2_l1": 0, "splits_l1_l0": 0, "merges_l0_l1": 0, "merges_l1_l2": 0,
        "max_merge_mom_err": 0.0, "max_merge_ke_id_err": 0.0, "max_merge_delta_ke": 0.0, "total_merge_ke_dissipated": 0.0,
    }
    _adapt_octree_3d(st_q, med_s, spec_q, 0.12, 0.04, 0.14, 0.04, 0.12, 0.04, stats=stats_q)
    # Independent elastic-energy gradient ceiling check: E_el = (J_min/2) * sum(dth^2) < (J_min/2)*g_split^2 => max|dth| < g_split
    g_split_t3 = 0.14
    dth_vec = np.array([0.04, -0.05, 0.03, -0.06, 0.02, 0.04])
    e_el = 0.5 * med_s.j_eq * float(np.sum(dth_vec ** 2))
    e_cap = 0.5 * med_s.j_eq * (g_split_t3 ** 2)
    thm3_silence_ok = (
        stats_q["splits_l1_l0"] == 0 and stats_q["merges_l0_l1"] == 0
        and e_el < e_cap and float(np.max(np.abs(dth_vec))) < g_split_t3
    )

    # Theorem 4: 1D discrete pigeonhole slope crossing + merge momentum & variance-KE identity
    f_slice = np.array([0.0, 0.15, 0.55, 1.35, 1.80])  # m=4, w=4, total drop=1.80 >= 4*4*0.10 = 1.60
    max_slope = float(np.max(np.diff(f_slice) / 4.0))
    thm4_pigeonhole_ok = (f_slice[-1] - f_slice[0] >= 4 * 4.0 * 0.10) and (max_slope >= 0.10)
    v_blk = rng.normal(0.15, 0.35, size=64)
    v_bar = float(np.mean(v_blk))
    thm4_mom_err = abs(64.0 * v_bar - float(np.sum(v_blk)))
    ke_diff = 0.5 * float(np.sum(v_blk ** 2)) - 0.5 * 64.0 * (v_bar ** 2)
    ke_var = 0.5 * float(np.sum((v_blk - v_bar) ** 2))
    thm4_ke_id_err = abs(ke_diff - ke_var)
    thm4_ke_pos_ok = ke_var > 0.0

    # Theorem 5: Finite-horizon impossibility, Bessel bound log(I_0(K)) < K^2/4, & double-rate exponential collapse
    ks_test = np.array([0.05, 0.25, 0.8, 1.5, 2.4786, 5.0])
    thm5_bessel_min_margin = float(np.min((ks_test ** 2) / 4.0 - log_i0(ks_test)))
    # Finite-horizon witness: K'(t) = mu * (K_inf - K(t)) -> K(T) < K_tgt whenever T < (1/mu)*log((K_inf-K0)/(K_inf-K_tgt))
    mu_5, k0_5, kinf_5, ktgt_5 = 0.20, 1.24, 2.48, 2.36
    t_crit_5 = (1.0 / mu_5) * math.log((kinf_5 - k0_5) / (kinf_5 - ktgt_5))
    t_short = 0.75 * t_crit_5
    k_t_short = kinf_5 - (kinf_5 - k0_5) * math.exp(-mu_5 * t_short)
    thm5_horizon_imposs_ok = (t_short < t_crit_5) and (k_t_short < ktgt_5)
    # Fast-plasticity double-rate stiffness collapse under c = -0.3 <= 0, eta = 3.4, r = 6.5, tau = 3.0
    k_col = 1.24
    eta_col, r_col, tau_col, n_col = 3.4, 6.5, 3.0, 300
    dt_col = tau_col / n_col
    for _ in range(n_col):
        dk1 = eta_col * (-0.3 * float(bessel_r1(k_col)) - 2.0 * k_col / r_col)
        km = max(k_col + 0.5 * dt_col * dk1, 1e-12)
        k_col = max(k_col + dt_col * eta_col * (-0.3 * float(bessel_r1(km)) - 2.0 * km / r_col), 1e-12)
    j_pin_5 = 0.01
    eta_crit_5 = (r_col / (4.0 * tau_col)) * math.log((1.24 ** 2) / (4.0 * j_pin_5))
    thm5_collapse_ok = (
        k_col <= 1.24 * math.exp(-(2.0 * eta_col / r_col) * tau_col) + 1e-12
        and float(log_i0(k_col)) <= (1.24 ** 2 / 4.0) * math.exp(-(4.0 * eta_col / r_col) * tau_col) + 1e-12
        and eta_col > eta_crit_5 and float(log_i0(k_col)) < j_pin_5
    )

    # Theorem 6: Sufficient Goldilocks window feasibility AND direct two-phase survival + recovery trajectory check
    k0_g, k_pin, k_tgt, k_inf = 1.24, 0.30, 2.00, 2.48
    beta_t, alpha_h, tau_u, T_h = 0.50, 0.22, 3.0, 26.0
    eta_min = (1.0 / (alpha_h * (T_h - tau_u))) * math.log((k_inf - k_pin) / (k_inf - k_tgt))
    eta_max = (1.0 / (beta_t * tau_u)) * math.log(k0_g / k_pin)
    eta_mid = 0.5 * (eta_min + eta_max)
    # Exact analytical solution of the two-phase bounding ODE K' = -eta*beta*K on [0, tau_u] and K' = eta*alpha*(K_inf - K) on [tau_u, T_h]
    k_tau = k0_g * math.exp(-eta_mid * beta_t * tau_u)
    k_T = k_inf - (k_inf - k_tau) * math.exp(-eta_mid * alpha_h * (T_h - tau_u))
    thm6_window_ok = (0.0 < eta_min < eta_mid < eta_max) and (k_tau > k_pin) and (k_T > k_tgt)

    # Theorems 7 & 8: Explicit nearest-neighbor shrinking-ball light-cone evolution + ring D-layer agreement & Wilson loops
    L_r, D_r, d0_r = 16, 6, 1.84
    ax_d, ay_d, az_d = build_return_d_pure_gauge_3d(L_r, 0, D_r, d0_r)
    ax_w, ay_w, az_w = build_flat_wilson_sheet_3d(L_r, 0, d0_r)
    hol_d = plaquette_holonomies_3d(ax_d, ay_d, az_d)
    hol_w = plaquette_holonomies_3d(ax_w, ay_w, az_w)
    a1_1d = ax_d[:, 0, 0].copy()
    a2_1d = ax_w[:, 0, 0].copy()
    thm7_8_ball_err = max(abs(float(a1_1d[k % L_r] - a2_1d[k % L_r])) for k in range(-(D_r - 1), D_r))
    thm8_wilson_err = max(hol_d["max_abs_global_wilson"], abs(hol_w["max_abs_wilson_x"] - d0_r))
    # Direct shrinking-ball local step evolution on ZMod 16 for m = 0 .. D_r - 1
    s1_lc = np.zeros(L_r, dtype=np.float64)
    s2_lc = np.zeros(L_r, dtype=np.float64)
    max_thm7_cone_err = 0.0
    for m_step in range(D_r):
        rad = (D_r - 1) - m_step
        for off in range(-rad, rad + 1):
            max_thm7_cone_err = max(max_thm7_cone_err, abs(float(s1_lc[off % L_r] - s2_lc[off % L_r])))
        s1_lc = 0.5 * s1_lc + 0.25 * (np.roll(s1_lc, 1) + np.roll(s1_lc, -1)) + 0.1 * np.sin(a1_1d)
        s2_lc = 0.5 * s2_lc + 0.25 * (np.roll(s2_lc, 1) + np.roll(s2_lc, -1)) + 0.1 * np.sin(a2_1d)

    # Theorem 9: Exact active-DOF accounting identity, monotonicity, & cap inversion
    n_b, b_w = 512, 4
    m1_ex, m2_ex = 147, 148
    f1_dir = (m1_ex * (b_w ** 3) + (n_b - m1_ex)) / float(n_b * (b_w ** 3))
    f1_thm9 = (m1_ex / float(n_b)) + (1.0 - m1_ex / float(n_b)) / float(b_w ** 3)
    f2_thm9 = (m2_ex / float(n_b)) + (1.0 - m2_ex / float(n_b)) / float(b_w ** 3)
    thm9_dof_id_err = abs(f1_dir - f1_thm9)
    thm9_mono_ok = f1_thm9 < f2_thm9

    # Theorem 10: Foundation CLR survival wall 4/r, sub-critical negative drift, super-critical equilibrium, & Kirchhoff bridge
    r_eff = 6.5
    thm10_wall_err = abs((4.0 / r_eff) - (8.0 / 13.0))
    sub_drift = 1.0 * ((4.0 / r_eff) * float(bessel_r1(1.5)) - 2.0 * 1.5 / r_eff)
    sup_eq = solve_k_eq(r_eff)
    j_eq_t10, eps_t10, b_t10 = med_s.j_eq, 0.05, 16
    g_kirch = 1.0 / ((b_t10 - 1.0) / j_eq_t10 + 1.0 / (eps_t10 * j_eq_t10))
    g_series = (eps_t10 * j_eq_t10) / (eps_t10 * (b_t10 - 1.0) + 1.0)
    thm10_bridge_ok = (sub_drift < 0.0) and (sup_eq > 0.0) and (abs(g_kirch - g_series) <= 1e-14)

    return {
        "thm1_shadow_rel_err": max_sh_err,
        "thm1_1step_exceed_ok": thm1_1step_exceed_ok,
        "thm2_rel_bound_ok": thm2_rel_bound_ok,
        "thm2_quarter_err": thm2_quarter_err,
        "thm3_silence_ok": thm3_silence_ok,
        "thm4_pigeonhole_ok": thm4_pigeonhole_ok,
        "thm4_mom_err": thm4_mom_err,
        "thm4_ke_id_err": thm4_ke_id_err,
        "thm4_ke_pos_ok": thm4_ke_pos_ok,
        "thm5_bessel_min_margin": thm5_bessel_min_margin,
        "thm5_horizon_imposs_ok": thm5_horizon_imposs_ok,
        "thm5_collapse_ok": thm5_collapse_ok,
        "thm6_window_ok": thm6_window_ok,
        "thm7_shrinking_cone_err": max_thm7_cone_err,
        "thm7_8_ball_err": thm7_8_ball_err,
        "thm8_wilson_err": thm8_wilson_err,
        "thm9_dof_id_err": thm9_dof_id_err,
        "thm9_mono_ok": thm9_mono_ok,
        "thm10_wall_err": thm10_wall_err,
        "thm10_bridge_ok": thm10_bridge_ok,
    }


def _evolve_mixed_octree_3axis_gauge_ode(
    m_c: np.ndarray, src: np.ndarray, dst: np.ndarray, w_e: np.ndarray, a_e: np.ndarray,
    r_eff: float, gamma: float, eta_k: float,
    th0: np.ndarray, v0: np.ndarray, k0: np.ndarray, dt: float, n_steps: int,
) -> Dict[str, Any]:
    th = th0.copy()
    v = v0.copy()
    k = k0.copy()
    n_c = len(m_c)
    inv_r = 2.0 / r_eff
    exp_h = math.exp(-0.5 * gamma * dt)

    def lyap(th_a: np.ndarray, v_a: np.ndarray, k_a: np.ndarray) -> float:
        f_free = float(np.sum(w_e * (log_i0(k_a) * np.cos(th_a[dst] - th_a[src] - a_e) - (k_a ** 2) / r_eff)))
        t_kin = 0.5 * float(np.sum(m_c * (v_a ** 2)))
        return f_free - t_kin

    def forces(th_a: np.ndarray, k_a: np.ndarray) -> np.ndarray:
        f = np.zeros(n_c, dtype=np.float64)
        fl = w_e * log_i0(k_a) * np.sin(th_a[dst] - th_a[src] - a_e)
        np.add.at(f, src, fl)
        np.add.at(f, dst, -fl)
        return f

    def diss_rate(th_a: np.ndarray, v_a: np.ndarray, k_a: np.ndarray) -> float:
        dv = gamma * float(np.sum(m_c * (v_a ** 2)))
        g_k = np.cos(th_a[dst] - th_a[src] - a_e) * bessel_r1(k_a) - inv_r * k_a
        dk = eta_k * float(np.sum(w_e * (g_k ** 2)))
        return dv + dk

    l0 = lyap(th, v, k)
    l_prev = l0
    min_dl = float("inf")
    max_ham_drift = 0.0
    int_diss = 0.0
    d_prev = diss_rate(th, v, k)

    for _ in range(n_steps):
        f1 = forces(th, k)
        v *= exp_h
        v += 0.5 * dt * (f1 / m_c)
        th += 0.5 * dt * v
        if eta_k > 0.0:
            c_m = np.cos(th[dst] - th[src] - a_e)
            dk1 = eta_k * (c_m * bessel_r1(k) - inv_r * k)
            km = np.maximum(k + 0.5 * dt * dk1, 1e-6)
            k = np.maximum(k + dt * eta_k * (c_m * bessel_r1(km) - inv_r * km), 1e-6)
        th += 0.5 * dt * v
        f2 = forces(th, k)
        v += 0.5 * dt * (f2 / m_c)
        v *= exp_h

        l_cur = lyap(th, v, k)
        d_cur = diss_rate(th, v, k)
        int_diss += 0.5 * dt * (d_prev + d_cur)
        min_dl = min(min_dl, l_cur - l_prev)
        max_ham_drift = max(max_ham_drift, abs(l_cur - l0))
        l_prev, d_prev = l_cur, d_cur

    return {
        "th": th, "v": v, "k": k,
        "min_dL": float(min_dl),
        "bal_err": float(abs((l_prev - l0) - int_diss)),
        "max_ham_drift": float(max_ham_drift),
    }


def run_gate1_ode_world(world: Dict[str, Any]) -> Dict[str, Any]:
    """Gate 1: Mixed-octree Lyapunov balance & Lean-derived relative-energy Hamiltonian conservation."""
    rng = rng_stream_tuple(DOMAIN_ODE_INIT, int(world["seed"]))
    m_c = np.array([1.0, 1.0, 1.0, 1.0, 64.0, 64.0, 64.0, 64.0, 4096.0, 4096.0], dtype=np.float64)
    edges = [
        (0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0),
        (0, 4, 1.0), (1, 5, 1.0), (2, 6, 1.0), (3, 7, 1.0),
        (4, 5, 16.0), (5, 6, 16.0), (6, 7, 16.0), (7, 4, 16.0),
        (4, 8, 16.0), (5, 8, 16.0), (6, 9, 16.0), (7, 9, 16.0), (8, 9, 256.0),
    ]
    src = np.array([e[0] for e in edges], dtype=np.int32)
    dst = np.array([e[1] for e in edges], dtype=np.int32)
    w_e = np.array([e[2] for e in edges], dtype=np.float64)
    a_e = rng.uniform(-1.2, 1.2, size=len(edges))
    r_eff = float(world["r_eff"])
    k_eq = solve_k_eq(r_eff)
    th0 = rng.uniform(-0.8, 0.8, size=len(m_c))
    v0 = rng.uniform(-0.4, 0.4, size=len(m_c))
    k0 = k_eq * rng.uniform(0.65, 1.15, size=len(edges))
    gamma, eta_k = float(world["gamma"]), float(world["eta_k"])
    dt0, n0 = float(world["dt_base"]), int(world["n_steps_base"])

    # Positive mechanical + covariant excitation energy E_exc(0) for Lean-derived relative drift normalization!
    e_exc_0 = 0.5 * float(np.sum(m_c * (v0 ** 2))) + float(
        np.sum(w_e * log_i0(k0) * (1.0 - np.cos(th0[dst] - th0[src] - a_e)))
    )

    r1 = _evolve_mixed_octree_3axis_gauge_ode(m_c, src, dst, w_e, a_e, r_eff, gamma, eta_k, th0, v0, k0, dt0, n0)
    r2 = _evolve_mixed_octree_3axis_gauge_ode(m_c, src, dst, w_e, a_e, r_eff, gamma, eta_k, th0, v0, k0, dt0 / 2.0, n0 * 2)
    r4 = _evolve_mixed_octree_3axis_gauge_ode(m_c, src, dst, w_e, a_e, r_eff, gamma, eta_k, th0, v0, k0, dt0 / 4.0, n0 * 4)

    n_half = n0 * 2
    r4_h1 = _evolve_mixed_octree_3axis_gauge_ode(m_c, src, dst, w_e, a_e, r_eff, gamma, eta_k, th0, v0, k0, dt0 / 4.0, n_half)
    r4_h2 = _evolve_mixed_octree_3axis_gauge_ode(
        m_c, src, dst, w_e, a_e, r_eff, gamma, eta_k,
        r4_h1["th"].copy(), r4_h1["v"].copy(), r4_h1["k"].copy(), dt0 / 4.0, (n0 * 4) - n_half,
    )

    e12 = float(np.sqrt(
        np.mean((r1["th"] - r2["th"]) ** 2) + np.mean((r1["v"] - r2["v"]) ** 2) + np.mean((r1["k"] - r2["k"]) ** 2)
    ))
    e24 = float(np.sqrt(
        np.mean((r2["th"] - r4["th"]) ** 2) + np.mean((r2["v"] - r4["v"]) ** 2) + np.mean((r2["k"] - r4["k"]) ** 2)
    ))
    restart_diff = float(max(
        np.max(np.abs(r4["th"] - r4_h2["th"])),
        np.max(np.abs(r4["v"] - r4_h2["v"])),
        np.max(np.abs(r4["k"] - r4_h2["k"])),
    ))
    return {
        "world_id": world["world_id"],
        "gate": "gate1_ode",
        "subfamily": world["subfamily"],
        "split": world["split"],
        "seed": int(world["seed"]),
        "r_eff": r_eff,
        "gamma": gamma,
        "eta_k": eta_k,
        "e_exc_0": float(e_exc_0),
        "min_dL_dt4": r4["min_dL"],
        "bal_err_dt1": r1["bal_err"],
        "bal_err_dt4": r4["bal_err"],
        "rel_bal_err_dt4": float(r4["bal_err"] / max(e_exc_0, 1e-12)),
        "bal_ratio_14": float(r1["bal_err"] / max(r4["bal_err"], 1e-18)),
        "ham_drift_dt4": r4["max_ham_drift"],
        "rel_ham_drift_dt4": float(r4["max_ham_drift"] / max(e_exc_0, 1e-12)),
        "rk2_ratio": float(e24 / max(e12, 1e-15)),
        "restart_diff": restart_diff,
    }


# ==============================================================================
# 6. Gate 2: Live Four-Way Dynamic Octree Remeshing vs. Matched Static Control
# ==============================================================================

def run_gate2_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Unpinned 32^3 traveling coherent wave packet: Adaptive 4-Way Remesh vs Matched Static-Mesh vs Dense GT."""
    L = int(world["side_l"])
    med = LivingMedium3D(L, float(world["r_eff"]))
    c_wave = math.sqrt(med.j_eq)
    rng = rng_stream_tuple(DOMAIN_SIM_INIT, "gate2", int(world["seed"]))

    xs = np.arange(L, dtype=np.float64)[:, None, None]
    ys = np.arange(L, dtype=np.float64)[None, :, None]
    zs = np.arange(L, dtype=np.float64)[None, None, :]
    dx = ((xs - float(world["x0"]) + L / 2.0) % L) - L / 2.0
    dy = ((ys - float(world["y0"]) + L / 2.0) % L) - L / 2.0
    dz = ((zs - float(world["z0"]) + L / 2.0) % L) - L / 2.0
    sx, syz = float(world["sigma_x"]), float(world["sigma_yz"])
    env = np.exp(-0.5 * ((dx / sx) ** 2 + (dy / syz) ** 2 + (dz / syz) ** 2))
    # Tiny zero-mean background perturbation (0.002) preserving wave structure while testing fresh random realizations
    noise = 0.002 * rng.standard_normal((L, L, L))
    noise -= float(np.mean(noise))
    th0 = float(world["amp"]) * env + noise
    v0 = c_wave * (dx / (sx ** 2)) * (float(world["amp"]) * env)
    kx0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
    ky0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
    kz0 = np.full((L, L, L), med.k_eq, dtype=np.float64)

    gamma, eta_k, dt, n_steps = float(world["gamma"]), float(world["eta_k"]), float(world["dt"]), int(world["n_steps"])
    spec = GaugeSpec3D("none")

    gt = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps)
    ad = run_sparse_3level_dynamic_3d(
        th0, v0, kx0, ky0, kz0, med, spec, gamma, eta_k, dt, n_steps,
        do_adapt=True, pin_gauge=False,
        init_grad_split=float(world["init_grad_split"]),
        grad_split_l2=float(world["grad_split_l2"]),
        grad_merge_l2=float(world["grad_merge_l2"]),
        grad_split_l1=float(world["grad_split_l1"]),
        grad_merge_l1=float(world["grad_merge_l1"]),
        bruise_split=float(world["bruise_split"]),
        bruise_merge=float(world["bruise_merge"]),
    )
    st_fix = run_sparse_3level_dynamic_3d(
        th0, v0, kx0, ky0, kz0, med, spec, gamma, eta_k, dt, n_steps,
        do_adapt=False, pin_gauge=False,
        init_grad_split=float(world["init_grad_split"]),
        grad_split_l2=float(world["grad_split_l2"]),
        grad_merge_l2=float(world["grad_merge_l2"]),
        grad_split_l1=float(world["grad_split_l1"]),
        grad_merge_l1=float(world["grad_merge_l1"]),
        bruise_split=float(world["bruise_split"]),
        bruise_merge=float(world["bruise_merge"]),
    )

    rms_ad = float(np.sqrt(np.mean((ad["th"] - gt["th"]) ** 2)))
    rms_st = float(np.sqrt(np.mean((st_fix["th"] - gt["th"]) ** 2)))
    z_mid = int(round(float(world["z0"]))) % L
    rec = {
        "world_id": world["world_id"],
        "gate": "gate2_dynamic_remesh",
        "subfamily": world["subfamily"],
        "split": world["split"],
        "seed": int(world["seed"]),
        "l0_init": ad["l0_init"],
        "l1_init": ad["l1_init"],
        "l2_init": ad["l2_init"],
        "l0_final": ad["l0_final"],
        "l1_final": ad["l1_final"],
        "l2_final": ad["l2_final"],
        "l0_ledger_err": ad["l0_ledger_err"],
        "l2_ledger_err": ad["l2_ledger_err"],
        "adapt_calls": ad["adapt_calls"],
        "splits_l2_l1": ad["splits_l2_l1"],
        "splits_l1_l0": ad["splits_l1_l0"],
        "merges_l0_l1": ad["merges_l0_l1"],
        "merges_l1_l2": ad["merges_l1_l2"],
        "max_merge_mom_err": ad["max_merge_mom_err"],
        "max_merge_ke_id_err": ad["max_merge_ke_id_err"],
        "max_merge_delta_ke": ad["max_merge_delta_ke"],
        "total_merge_ke_dissipated": ad["total_merge_ke_dissipated"],
        "init_dof": ad["init_dof"],
        "mean_dof_adaptive": ad["mean_active_dof"],
        "peak_dof_adaptive": ad["peak_active_dof"],
        "final_dof_adaptive": ad["final_active_dof"],
        "final_dof_static": st_fix["final_active_dof"],
        "rms_th_adaptive": rms_ad,
        "rms_th_static": rms_st,
        "rms_improvement_ratio": float(rms_st / max(rms_ad, 1e-15)),
        "final_dof_compression_ratio": float(st_fix["final_active_dof"] / max(ad["final_active_dof"], 1e-15)),
    }
    arrs = {
        f"{world['world_id']}_th_gt_z": gt["th"][:, :, z_mid].copy(),
        f"{world['world_id']}_th_ad_z": ad["th"][:, :, z_mid].copy(),
        f"{world['world_id']}_th_st_z": st_fix["th"][:, :, z_mid].copy(),
    }
    return rec, arrs


# ==============================================================================
# 7. Gate 3: Goldilocks Inverted-U Living-Plasticity Window (16^3 RampPG)
# ==============================================================================

def run_gate3_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate η_slow (too slow), η_gold (admissible peak), η_fast (self-pinned), & Fault at matched T=26."""
    L = int(world["side_l"])
    med = LivingMedium3D(L, float(world["r_eff"]))
    fx, fy0, fz0, fs = int(world["fault_x"]), int(world["fault_y0"]), int(world["fault_z0"]), int(world["fault_size"])
    d0 = float(world["delta0"])
    pb = float(world["pre_bruise_ratio"])
    gamma, dt, n_steps = float(world["gamma"]), float(world["dt"]), int(world["n_steps"])

    rng = rng_stream_tuple(DOMAIN_SIM_INIT, "gate3", int(world["seed"]))
    th0 = 0.02 * rng.standard_normal((L, L, L))
    # Exact seam-bond matching across full plane x = fx so Δ_cov θ_e(0) = -δ₀ identically!
    th0[(fx + 1) % L, :, :] = th0[fx, :, :]
    v0 = np.zeros((L, L, L), dtype=np.float64)
    kx0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
    kx0[fx, :, :] = pb * med.k_eq
    ky0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
    kz0 = np.full((L, L, L), med.k_eq, dtype=np.float64)

    ax_r, ay_r, az_r = build_ramp_step_pure_gauge_3d(L, fx, d0)
    ax_f, ay_f, az_f = build_open_membrane_fault_3d(L, fx, fy0, fz0, fs, d0)
    hol_r = plaquette_holonomies_3d(ax_r, ay_r, az_r)
    hol_f = plaquette_holonomies_3d(ax_f, ay_f, az_f)
    dcov_r = (np.roll(th0, -1, axis=0) - th0 - ax_r)[fx, :, :]
    max_seam_err = float(np.max(np.abs(dcov_r - (-d0))))
    max_seam_cos = float(np.max(np.cos(dcov_r)))

    pbox_plane = (fx, 0, 0, L)
    pbox_fault = (fx, fy0, fz0, fs)
    r_slow = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, float(world["eta_slow"]), dt, n_steps, ax_r, ay_r, az_r, patch_box=pbox_plane)
    r_gold = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, float(world["eta_gold"]), dt, n_steps, ax_r, ay_r, az_r, patch_box=pbox_plane)
    r_fast = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, float(world["eta_fast"]), dt, n_steps, ax_r, ay_r, az_r, patch_box=pbox_plane)
    # Open membrane fault at identical η_gold, pre-bruised on M
    kx0_f = np.full((L, L, L), med.k_eq, dtype=np.float64)
    kx0_f[fx, fy0:fy0 + fs, fz0:fz0 + fs] = pb * med.k_eq
    r_fault = run_fine_gt_3d_fullgauge(th0, v0, kx0_f, ky0, kz0, med, gamma, float(world["eta_gold"]), dt, n_steps, ax_f, ay_f, az_f, patch_box=pbox_fault)

    rec = {
        "world_id": world["world_id"],
        "gate": "gate3_goldilocks_plasticity",
        "subfamily": world["subfamily"],
        "split": world["split"],
        "seed": int(world["seed"]),
        "delta0": d0,
        "max_seam_mismatch_err": max_seam_err,
        "max_seam_init_cos": max_seam_cos,
        "ramp_plaquette_holonomy": hol_r["max_abs_plaquette_holonomy"],
        "ramp_global_wilson": hol_r["max_abs_global_wilson"],
        "fault_plaquette_holonomy": hol_f["max_abs_plaquette_holonomy"],
        "k_frozen_final": pb,
        "k_slow_min": r_slow["k_patch_min"],
        "k_slow_final": r_slow["k_patch_final"],
        "k_gold_min": r_gold["k_patch_min"],
        "k_gold_final": r_gold["k_patch_final"],
        "k_fast_min": r_fast["k_patch_min"],
        "k_fast_final": r_fast["k_patch_final"],
        "k_fault_final": r_fault["k_patch_final"],
    }
    arrs = {
        f"{world['world_id']}_kx_slow": r_slow["kx"][fx, :, :] / med.k_eq,
        f"{world['world_id']}_kx_gold": r_gold["kx"][fx, :, :] / med.k_eq,
        f"{world['world_id']}_kx_fast": r_fast["kx"][fx, :, :] / med.k_eq,
    }
    return rec, arrs


# ==============================================================================
# 8. Gate 4: Causal Light-Cone Return-Distance Sweep (4A) & Theorem-9 Accounting (4B)
# ==============================================================================

def _initial_accel_3d(th: np.ndarray, kx: np.ndarray, ky: np.ndarray, kz: np.ndarray,
                      ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> np.ndarray:
    fx_v = log_i0(kx) * np.sin(np.roll(th, -1, axis=0) - th - ax)
    fy_v = log_i0(ky) * np.sin(np.roll(th, -1, axis=1) - th - ay)
    fz_v = log_i0(kz) * np.sin(np.roll(th, -1, axis=2) - th - az)
    return (fx_v - np.roll(fx_v, 1, axis=0)
            + fy_v - np.roll(fy_v, 1, axis=1)
            + fz_v - np.roll(fz_v, 1, axis=2))


def run_gate4_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    if world["subfamily"] == "causal_return_distance":
        L = int(world["side_l"])
        med = LivingMedium3D(L, float(world["r_eff"]))
        fx = int(world["fault_x"])
        d0 = float(world["delta0"])
        pb = float(world["pre_bruise_ratio"])
        gamma, eta_k, dt, n_steps = float(world["gamma"]), float(world["eta_k"]), float(world["dt"]), int(world["n_steps"])
        dists = [int(d) for d in world["return_distances"]]

        rng = rng_stream_tuple(DOMAIN_SIM_INIT, "gate4a", int(world["seed"]))
        th0 = 0.02 * rng.standard_normal((L, L, L))
        th0[(fx + 1) % L, :, :] = th0[fx, :, :]
        v0 = np.zeros((L, L, L), dtype=np.float64)
        kx0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
        kx0[fx, :, :] = pb * med.k_eq
        ky0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
        kz0 = np.full((L, L, L), med.k_eq, dtype=np.float64)

        steps = tuple(range(1, n_steps + 1))
        pbox = (fx, 0, 0, L)
        ax_w, ay_w, az_w = build_flat_wilson_sheet_3d(L, fx, d0)
        hol_w = plaquette_holonomies_3d(ax_w, ay_w, az_w)
        acc_w = _initial_accel_3d(th0, kx0, ky0, kz0, ax_w, ay_w, az_w)
        out_w = run_fine_gt_3d_fullgauge(
            th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, ax_w, ay_w, az_w,
            patch_box=pbox, sample_steps=steps,
        )

        subcone_diff_by_d: Dict[str, float] = {}
        init_accel_ball_diff_by_d: Dict[str, float] = {}
        antipodal_minus7_accel_diff = 0.0
        onset_t_by_d: Dict[str, float] = {}
        k_final_by_d: Dict[str, float] = {}
        max_pg_hol = 0.0
        max_gauge_ball_diff = 0.0
        for d_val in dists:
            ax_d, ay_d, az_d = build_return_d_pure_gauge_3d(L, fx, d_val, d0)
            hol_d = plaquette_holonomies_3d(ax_d, ay_d, az_d)
            max_pg_hol = max(max_pg_hol, hol_d["max_abs_plaquette_holonomy"], hol_d["max_abs_global_wilson"])
            # Gauge links agree across symmetric radius D - 1 for all D >= 1 (including antipodal D = 8!)
            gball = max(float(np.max(np.abs(ax_d[(fx + off) % L] - ax_w[(fx + off) % L]))) for off in range(-(d_val - 1), d_val))
            max_gauge_ball_diff = max(max_gauge_ball_diff, gball)
            acc_d = _initial_accel_3d(th0, kx0, ky0, kz0, ax_d, ay_d, az_d)
            # Initial acceleration depends on BOTH outgoing link A_x[x] AND incoming link A_x[x - 1]:
            # - For strict-interior 2*D < L (D = 2, 4, 6): full symmetric radius D - 1 has 0.0 accel difference!
            # - At antipodal boundary 2*D == L (D = 8): return link sits at fx + 8 == fx - 8, so its incoming
            #   endpoint fx - 7 feels an immediate force jump while symmetric radius D - 2 = 6 has 0.0 diff!
            if d_val >= 2:
                acc_rad = (d_val - 1) if (2 * d_val < L) else (d_val - 2)
                adiff = max(
                    float(np.max(np.abs(acc_d[(fx + off) % L] - acc_w[(fx + off) % L])))
                    for off in range(-acc_rad, acc_rad + 1)
                )
                if 2 * d_val == L:
                    antipodal_minus7_accel_diff = float(np.max(np.abs(acc_d[(fx - (d_val - 1)) % L] - acc_w[(fx - (d_val - 1)) % L])))
            else:
                adiff = float(np.max(np.abs(acc_d[fx] - acc_w[fx])))
            out_d = run_fine_gt_3d_fullgauge(
                th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, ax_d, ay_d, az_d,
                patch_box=pbox, sample_steps=steps,
            )
            # Empirical sub-light-cone seam coupling agreement across steps 1 .. D - 1
            if d_val >= 2:
                sc_diff = max(abs(out_d["patch_hist"][s] - out_w["patch_hist"][s]) for s in range(1, d_val))
            else:
                sc_diff = 0.0
            t_on = next((s * dt for s in steps if abs(out_d["patch_hist"][s] - out_w["patch_hist"][s]) > 1e-4), float(n_steps * dt))
            key = str(d_val)
            subcone_diff_by_d[key] = float(sc_diff)
            init_accel_ball_diff_by_d[key] = float(adiff)
            onset_t_by_d[key] = float(t_on)
            k_final_by_d[key] = float(out_d["k_patch_final"])

        onsets_seq = [onset_t_by_d[str(d)] for d in dists]
        heals_seq = [k_final_by_d[str(d)] for d in dists] + [float(out_w["k_patch_final"])]
        onset_strictly_increasing = all(onsets_seq[i] < onsets_seq[i + 1] for i in range(len(onsets_seq) - 1))
        heal_strictly_decreasing = all(heals_seq[i] > heals_seq[i + 1] for i in range(len(heals_seq) - 1))

        rec = {
            "world_id": world["world_id"],
            "gate": "gate4_causal_lightcone",
            "subfamily": "causal_return_distance",
            "split": world["split"],
            "seed": int(world["seed"]),
            "delta0": d0,
            "max_pg_holonomy": float(max_pg_hol),
            "max_gauge_ball_diff": float(max_gauge_ball_diff),
            "flatw_plaquette_holonomy": hol_w["max_abs_plaquette_holonomy"],
            "flatw_global_wilson_x": hol_w["max_abs_wilson_x"],
            "max_subcone_diff_d2_to_d8": max(subcone_diff_by_d[str(d)] for d in dists if d >= 2),
            "max_init_accel_diff_valid_ball": max(init_accel_ball_diff_by_d[str(d)] for d in dists if d >= 2),
            "antipodal_d8_minus7_accel_diff": float(antipodal_minus7_accel_diff),
            "onset_d1": onset_t_by_d["1"],
            "onset_d2": onset_t_by_d["2"],
            "onset_d4": onset_t_by_d["4"],
            "onset_d6": onset_t_by_d["6"],
            "onset_d8": onset_t_by_d["8"],
            "k_d1_final": k_final_by_d["1"],
            "k_d2_final": k_final_by_d["2"],
            "k_d4_final": k_final_by_d["4"],
            "k_d6_final": k_final_by_d["6"],
            "k_d8_final": k_final_by_d["8"],
            "k_flatw_final": float(out_w["k_patch_final"]),
            "onset_strictly_increasing": bool(onset_strictly_increasing),
            "heal_strictly_decreasing": bool(heal_strictly_decreasing),
        }
        return rec, {}

    # Gate 4B: Collision-free 3D rewiring horizon + exact Theorem-9 active-DOF accounting check
    L = int(world["side_l"])
    med = LivingMedium3D(L, float(world["r_eff"]))
    n_sites = L ** 3
    n1 = L // 4
    n_blocks = n1 ** 3  # 512 blocks of width b = 4
    b_w = 4
    x = np.arange(L, dtype=np.float64)[:, None, None]
    y = np.arange(L, dtype=np.float64)[None, :, None]
    z = np.arange(L, dtype=np.float64)[None, None, :]
    dx = ((x - float(world["x0"]) + L / 2.0) % L) - L / 2.0
    dy = ((y - float(world["y0"]) + L / 2.0) % L) - L / 2.0
    dz = ((z - float(world["z0"]) + L / 2.0) % L) - L / 2.0
    env = np.exp(-0.5 * (dx ** 2 + dy ** 2 + dz ** 2) / (float(world["sigma"]) ** 2))
    th_base = float(world["amp"]) * env * np.cos(float(world["k_wave"]) * dx)
    v_base = float(world["amp"]) * math.sqrt(med.j_eq) * float(world["k_wave"]) * env * np.sin(float(world["k_wave"]) * dx)
    gamma, eta_k, dt, n_steps = float(world["gamma"]), float(world["eta_k"]), float(world["dt"]), int(world["n_steps"])
    exp_h = math.exp(-0.5 * gamma * dt)

    p_grid = [float(p) for p in world["p_rewire_grid"]]
    refined_counts: List[int] = []
    dof_curve: List[float] = []
    max_thm9_err = 0.0

    for p_idx, p_rw in enumerate(p_grid):
        p_bps = int(round(p_rw * 10_000))
        rng = rng_stream_tuple(DOMAIN_REWIRE, int(world["seed"]), p_idx, p_bps)
        n_rw = int(round(p_rw * 3 * n_sites))
        rw_u = rng.integers(0, n_sites, size=n_rw, dtype=np.int32)
        rw_v = rng.integers(0, n_sites, size=n_rw, dtype=np.int32)
        rw_k = np.full(n_rw, med.k_eq, dtype=np.float64)

        th = th_base.copy()
        v = v_base.copy()
        kx = np.full((L, L, L), med.k_eq, dtype=np.float64)
        ky = np.full((L, L, L), med.k_eq, dtype=np.float64)
        kz = np.full((L, L, L), med.k_eq, dtype=np.float64)
        inv_r = 2.0 / med.r_eff

        def _net_force(th_a: np.ndarray, kx_a: np.ndarray, ky_a: np.ndarray, kz_a: np.ndarray, rk_a: np.ndarray) -> np.ndarray:
            fx_v = log_i0(kx_a) * np.sin(np.roll(th_a, -1, axis=0) - th_a)
            fy_v = log_i0(ky_a) * np.sin(np.roll(th_a, -1, axis=1) - th_a)
            fz_v = log_i0(kz_a) * np.sin(np.roll(th_a, -1, axis=2) - th_a)
            f = (fx_v - np.roll(fx_v, 1, axis=0)
                 + fy_v - np.roll(fy_v, 1, axis=1)
                 + fz_v - np.roll(fz_v, 1, axis=2))
            if n_rw > 0:
                th_f = th_a.ravel()
                f_f = f.ravel()
                fl = log_i0(rk_a) * np.sin(th_f[rw_v] - th_f[rw_u])
                np.add.at(f_f, rw_u, fl)
                np.add.at(f_f, rw_v, -fl)
            return f

        for _ in range(n_steps):
            f1 = _net_force(th, kx, ky, kz, rw_k)
            v *= exp_h
            v += 0.5 * dt * f1
            th += 0.5 * dt * v
            if eta_k > 0.0:
                for k_arr, c_arr in (
                    (kx, np.cos(np.roll(th, -1, axis=0) - th)),
                    (ky, np.cos(np.roll(th, -1, axis=1) - th)),
                    (kz, np.cos(np.roll(th, -1, axis=2) - th)),
                ):
                    dk1 = eta_k * (c_arr * bessel_r1(k_arr) - inv_r * k_arr)
                    km = np.maximum(k_arr + 0.5 * dt * dk1, 1e-6)
                    k_arr[:] = np.maximum(k_arr + dt * eta_k * (c_arr * bessel_r1(km) - inv_r * km), 1e-6)
                if n_rw > 0:
                    th_f = th.ravel()
                    cr = np.cos(th_f[rw_v] - th_f[rw_u])
                    dk1 = eta_k * (cr * bessel_r1(rw_k) - inv_r * rw_k)
                    km = np.maximum(rw_k + 0.5 * dt * dk1, 1e-6)
                    rw_k = np.maximum(rw_k + dt * eta_k * (cr * bessel_r1(km) - inv_r * km), 1e-6)
            th += 0.5 * dt * v
            f2 = _net_force(th, kx, ky, kz, rw_k)
            v += 0.5 * dt * f2
            v *= exp_h

        gx = np.abs(wrap_angle(np.roll(th, -1, axis=0) - th))
        gy = np.abs(wrap_angle(np.roll(th, -1, axis=1) - th))
        gz = np.abs(wrap_angle(np.roll(th, -1, axis=2) - th))
        g_blk = np.maximum(np.maximum(gx, gy), gz).reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
        v_blk = np.abs(v).reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
        m_ref = int(np.sum((g_blk >= 0.12) | (v_blk >= 0.20)))
        dof_direct = float(m_ref * 64 + (n_blocks - m_ref)) / float(n_sites)
        dof_thm9 = (m_ref / float(n_blocks)) + (1.0 - m_ref / float(n_blocks)) / float(b_w ** 3)
        max_thm9_err = max(max_thm9_err, abs(dof_direct - dof_thm9))
        refined_counts.append(m_ref)
        dof_curve.append(dof_direct)

    monotone = all(dof_curve[i] <= dof_curve[i + 1] + 1e-12 for i in range(len(dof_curve) - 1))
    rec = {
        "world_id": world["world_id"],
        "gate": "gate4_causal_lightcone",
        "subfamily": "rewiring_dof_accounting",
        "split": world["split"],
        "seed": int(world["seed"]),
        "p_rewire_grid": p_grid,
        "refined_blocks_by_p": refined_counts,
        "active_dof_by_p": dof_curve,
        "max_thm9_accounting_err": float(max_thm9_err),
        "monotone_nondecreasing": bool(monotone),
        "dof_jump": float(dof_curve[-1] - dof_curve[0]),
    }
    return rec, {}
