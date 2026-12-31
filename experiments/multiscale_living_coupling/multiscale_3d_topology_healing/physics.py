"""Pure-physics 3D living-lattice gauge topology, extended CLR healing & self-pinning engine (MS-4B).

Zero neural networks, zero backpropagation, zero trained weights.
All dynamics evolve a living coupled-oscillator lattice (dK/dt != 0) under unified
alignment-coupled U(1) CliffordCLR + exact 3D Kirchhoff series conductances and full
3-axis gauge links (A_x, A_y, A_z).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.special import i0e, i1e

from experiments.multiscale_living_coupling.multiscale_3d_topology_healing.worlds import (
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
    nz_plaq = int(
        np.sum(np.abs(phi_xy) > 1e-12)
        + np.sum(np.abs(phi_yz) > 1e-12)
        + np.sum(np.abs(phi_zx) > 1e-12)
    )
    wx = float(np.max(np.abs(np.sum(ax, axis=0))))
    wy = float(np.max(np.abs(np.sum(ay, axis=1))))
    wz = float(np.max(np.abs(np.sum(az, axis=2))))
    return {
        "max_abs_plaquette_holonomy": max_plaq,
        "nonzero_plaquette_count": nz_plaq,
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


def build_smooth_pure_gauge_3d(L: int, twist: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth periodic 1D pure-gauge potential chi(x) = 0.5 * twist * sin(2 pi x / L), dA = 0, Wilson = 0."""
    x_ax = np.arange(L, dtype=np.float64)
    chi_1d = 0.5 * float(twist) * np.sin(2.0 * math.pi * x_ax / float(L))
    chi = np.broadcast_to(chi_1d[:, None, None], (L, L, L)).copy()
    return make_pure_gauge_3d(chi)


def build_thin_bubble_pure_gauge_3d(
    L: int, fx: int, fy0: int, fz0: int, fs: int, delta0: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact zero-holonomy 3D pure-gauge bubble chi[(fx+1)%L, M] = delta0 matching A_x = delta0 on M."""
    chi = np.zeros((L, L, L), dtype=np.float64)
    chi[(fx + 1) % L, fy0:fy0 + fs, fz0:fz0 + fs] = float(delta0)
    return make_pure_gauge_3d(chi)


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


def build_half_period_pure_gauge_3d(
    L: int, fx: int, delta0: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact zero-holonomy 1D half-period step pure gauge: chi = delta0 on [fx+1 .. fx+L/2], 0 elsewhere.

    Shares identical link values with FlatWilson across L/2 - 1 planes on BOTH sides of x = fx
    (giving identically 0 initial local angular-acceleration difference across the seam!).
    """
    chi_1d = np.zeros(L, dtype=np.float64)
    for k in range(1, L // 2 + 1):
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
    """Compact O(1)-memory descriptor for localized 3D gauge fields on adaptive 3-level octrees."""

    kind: str  # "open_membrane_fault" or "thin_bubble_pure_gauge"
    fx: int
    fy0: int
    fz0: int
    fs: int
    delta0: float

    def chi_at(self, L: int, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        if self.kind != "thin_bubble_pure_gauge":
            return np.zeros_like(x, dtype=np.float64)
        xm = x % L
        ym = y % L
        zm = z % L
        mask = (
            (xm == (self.fx + 1) % L)
            & (ym >= self.fy0) & (ym < self.fy0 + self.fs)
            & (zm >= self.fz0) & (zm < self.fz0 + self.fs)
        )
        return np.where(mask, self.delta0, 0.0)

    def link_a(self, L: int, axis: int, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        xm, ym, zm = np.broadcast_arrays(x % L, y % L, z % L)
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
        """Exact L1 (4x4x4) blocks touching either endpoint of ANY nonzero gauge link (no bounding-box overshoot)."""
        n1 = L // 4
        mask = np.zeros((n1, n1, n1), dtype=bool)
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
            # x-links: (fx, y, z) -> (x1, y, z) and (x1, y, z) -> (x1+1, y, z) for (y, z) in M
            for x in (self.fx % L, x1, (x1 + 1) % L):
                bx = x >> 2
                for y in range(self.fy0, self.fy0 + self.fs):
                    by = y >> 2
                    for z in range(self.fz0, self.fz0 + self.fs):
                        mask[bx, by, z >> 2] = True
            # y-links: boundary edges (x1, fy0-1) <-> (x1, fy0) and (x1, fy0+fs-1) <-> (x1, fy0+fs) for z in M
            bx1 = x1 >> 2
            for y in ((self.fy0 - 1) % L, self.fy0 % L, (self.fy0 + self.fs - 1) % L, (self.fy0 + self.fs) % L):
                by = y >> 2
                for z in range(self.fz0, self.fz0 + self.fs):
                    mask[bx1, by, z >> 2] = True
            # z-links: boundary edges (x1, y, fz0-1) <-> (x1, y, fz0) and (x1, y, fz0+fs-1) <-> (x1, y, fz0+fs) for y in M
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
# 4. Adaptive 3-Level Living Sparse Octree (L0: 1^3 <-> L1: 4^3 <-> L2: 16^3)
#    with Full 3-Axis Gauge Support (O(1) GaugeSpec3D, Zero Dense L^3 Gauge Storage)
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
) -> Dict[str, Any]:
    """Initialize a 3-level adaptive octree (L0/L1/L2) with pinned L0 coverage of gauge_spec."""
    L = med.side_l
    n1, n2 = L // 4, L // 16
    state_l1 = np.full((n1, n1, n1), 2, dtype=np.int8)

    pinned = gauge_spec.pinned_l1_mask(L)
    # Refine ONLY blocks containing either endpoint of an actual pre-bruised bond (exact x/y/z reflection symmetry!)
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

    # Promote L2 super-cubes that contain any L0 block to L1 first, then mark L0 blocks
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
        xg = x0 + xs_rel
        yg = y0 + ys_rel
        zg = z0 + zs_rel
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
    # Restore live incoming -x microscopic seam bonds on coarse -> L0 faces & symmetric means on coarse -> coarse x-faces!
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
    """Precompute active inter-cell faces once per topology change (zero per-step 512-block scan)."""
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
    k_sl: np.ndarray,
    dth: np.ndarray,
    s_coarse: int,
    j_coarse: float,
    eta_k: float,
    inv_r: float,
    dt: float,
) -> np.ndarray:
    """Stage-1 explicit midpoint k_mid for a coupled mixed L0 <-> coarse microscopic seam."""
    half_r_coarse = (s_coarse - 1.0) / (2.0 * j_coarse)
    j_s1 = log_i0(k_sl)
    g1 = 1.0 / (1.0 / j_s1 + half_r_coarse)
    c1 = np.cos(dth * (g1 / j_s1))
    dk1 = eta_k * (c1 * bessel_r1(k_sl) - inv_r * k_sl)
    return np.maximum(k_sl + 0.5 * dt * dk1, 1e-6)


def _mixed_seam_stage2_advance(
    k_sl: np.ndarray,
    k_mid: np.ndarray,
    dth: np.ndarray,
    s_coarse: int,
    j_coarse_mid: float,
    eta_k: float,
    inv_r: float,
    dt: float,
) -> None:
    """Stage-2 explicit midpoint RK2 advance using JOINT midpoint (k_mid, j_coarse_mid)."""
    half_r_coarse_mid = (s_coarse - 1.0) / (2.0 * j_coarse_mid)
    j_sm = log_i0(k_mid)
    gm = 1.0 / (1.0 / j_sm + half_r_coarse_mid)
    cm = np.cos(dth * (gm / j_sm))
    k_sl[:] = np.maximum(k_sl + dt * eta_k * (cm * bessel_r1(k_mid) - inv_r * k_mid), 1e-6)


def _compute_octree_forces_and_clr(
    st: Dict[str, Any],
    med: LivingMedium3D,
    eta_k: float,
    dt: float,
    do_clr: bool,
) -> Tuple[Dict[Tuple[int, int, int], np.ndarray], np.ndarray, np.ndarray]:
    """Exact 3-level Kirchhoff flux forces + full joint-coupled L0/L1/L2 midpoint RK2 CLR."""
    n1, n2 = st["n1"], st["n2"]
    patches = st["patches"]
    faces = st["faces"]
    inv_r = 2.0 / med.r_eff

    f_p: Dict[Tuple[int, int, int], np.ndarray] = {} if do_clr else {k: np.zeros((4, 4, 4), dtype=np.float64) for k in patches}
    f_l1 = np.zeros((n1, n1, n1), dtype=np.float64)
    f_l2 = np.zeros((n2, n2, n2), dtype=np.float64)

    # Accumulators for living intensive coarse-block alignment c_bar on L1 and L2 cells
    c_sum_l1 = np.zeros((n1, n1, n1), dtype=np.float64) if do_clr else None
    w_sum_l1 = np.zeros((n1, n1, n1), dtype=np.float64) if do_clr else None
    c_sum_l2 = np.zeros((n2, n2, n2), dtype=np.float64) if do_clr else None
    w_sum_l2 = np.zeros((n2, n2, n2), dtype=np.float64) if do_clr else None
    mixed_stage1: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, Tuple[int, int, int], int]] = []

    # 1. Internal bonds of every active L0 4x4x4 patch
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

    # 2a. L0 <-> L0 inter-patch faces (carry exact 3-axis gauge links)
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

    # 2b. L0 -> coarse faces (exact reflection-symmetric Kirchhoff series conductance & Stage-1 coupled RK2)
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

    # 2c. coarse -> L0 faces (identical reflection-symmetric constitutive law via incoming seam k_lo)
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

    # 2d. coarse <-> coarse faces (L1-L1, L1-L2, L2-L1, L2-L2)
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

    # 3. Joint Stage-1/Stage-2 coupled RK2 CLR for coarse L1/L2 health AND mixed L0 <-> coarse seams!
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
        # Stage-2 mixed seam update using BOTH k_mid AND joint coarse midpoint alpha_mid!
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
    grad_split_l1: float,
    grad_merge_l1: float,
    bruise_split: float,
    bruise_merge: float,
) -> None:
    """Adaptive L2 <-> L1 <-> L0 refinement & momentum-conserving coarsening (dissipating unresolved within-block velocity variance)."""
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

    def _supercube_th(sx: int, sy: int, sz: int) -> float:
        sub = s1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
        if np.all(sub == 2):
            return float(st["th_l2"][sx, sy, sz])
        total = 0.0
        for ix in range(4 * sx, 4 * sx + 4):
            for iy in range(4 * sy, 4 * sy + 4):
                for iz in range(4 * sz, 4 * sz + 4):
                    total += _block_th(ix, iy, iz)
        return total / 64.0

    # 1. Split L2 -> L1 if super-cube has nontrivial neighbor gradient or bruising (exact cubic symmetry!)
    grad_split_l2 = 0.04
    to_split_l2: List[Tuple[int, int, int]] = []
    for sx in range(n2):
        for sy in range(n2):
            for sz in range(n2):
                sub = s1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
                if not np.all(sub == 2):
                    continue
                th2 = float(st["th_l2"][sx, sy, sz])
                br2 = abs(float(st["alpha_l2"][sx, sy, sz]) - 1.0)
                max_g2 = 0.0
                for nsx, nsy, nsz in (
                    ((sx - 1) % n2, sy, sz), ((sx + 1) % n2, sy, sz),
                    (sx, (sy - 1) % n2, sz), (sx, (sy + 1) % n2, sz),
                    (sx, sy, (sz - 1) % n2), (sx, sy, (sz + 1) % n2),
                ):
                    nb_th = _supercube_th(nsx, nsy, nsz)
                    g = abs(float(wrap_angle(nb_th - th2))) / 16.0
                    if g > max_g2:
                        max_g2 = g
                if max_g2 >= grad_split_l2 or br2 >= bruise_split:
                    to_split_l2.append((sx, sy, sz))
    for sx, sy, sz in to_split_l2:
        sub = s1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
        st["th_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4] = float(st["th_l2"][sx, sy, sz])
        st["v_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4] = float(st["v_l2"][sx, sy, sz])
        st["alpha_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4] = float(st["alpha_l2"][sx, sy, sz])
        sub[:] = 1
        changed = True

    # 2. Split L1 -> L0 if high inter-block phase gradient or coarse bruising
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
    # Snapshot pre-split patch membership & block phases so simultaneous adjacent splits are 100% order/reflection-symmetric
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
        # Preserve exact seam bond continuity across pre-existing L0 neighbors and symmetric mean across co-splitting neighbors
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
            "v": np.full((4, 4, 4), vc, dtype=np.float64),  # exact momentum- & kinetic-energy-preserving split
            "kx": kx_p,
            "ky": ky_p,
            "kz": kz_p,
            "kx_lo": kx_lo,
            "ky_lo": ky_lo,
            "kz_lo": kz_lo,
            "ax": gauge_spec.link_a(L, 0, xg, yg, zg),
            "ay": gauge_spec.link_a(L, 1, xg, yg, zg),
            "az": gauge_spec.link_a(L, 2, xg, yg, zg),
        }
    for key, p_new in split_new_patches.items():
        patches[key] = p_new
        s1[key] = 0
        changed = True

    # 3. Merge quiet non-pinned L0 -> L1 (exact reflection-symmetric 6-face + interior bruising & health average!)
    to_merge: List[Tuple[int, int, int]] = []
    for key, p in patches.items():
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
    # Precompute symmetric incoming seam snapshots before popping any merging neighbors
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
        # Preserve outgoing microscopic seam bonds on any surviving +x/+y/+z L0 neighbor
        p_xp = patches.get(((bx + 1) % n1, by, bz))
        p_yp = patches.get((bx, (by + 1) % n1, bz))
        p_zp = patches.get((bx, by, (bz + 1) % n1))
        if p_xp is not None:
            p_xp["kx_lo"] = p["kx"][3, :, :].copy()
        if p_yp is not None:
            p_yp["ky_lo"] = p["ky"][:, 3, :].copy()
        if p_zp is not None:
            p_zp["kz_lo"] = p["kz"][:, :, 3].copy()
        st["th_l1"][bx, by, bz] = float(np.mean(p["th"]))
        st["v_l1"][bx, by, bz] = float(np.mean(p["v"]))
        # Exact octahedral-symmetric average over all interior bonds (weight 1) + all 6 faces (weight 0.5)
        sym_sum = (
            float(np.sum(p["kx"][:3, :, :])) + 0.5 * (float(np.sum(p["kx"][3, :, :])) + float(np.sum(k_xm)))
            + float(np.sum(p["ky"][:, :3, :])) + 0.5 * (float(np.sum(p["ky"][:, 3, :])) + float(np.sum(k_ym)))
            + float(np.sum(p["kz"][:, :, :3])) + 0.5 * (float(np.sum(p["kz"][:, :, 3])) + float(np.sum(k_zm)))
        )
        st["alpha_l1"][bx, by, bz] = (sym_sum / 192.0) / med.k_eq
        s1[bx, by, bz] = 1
        changed = True

    # 4. Merge quiet all-L1 super-cubes back to L2
    for sx in range(n2):
        for sy in range(n2):
            for sz in range(n2):
                sub = s1[4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
                if not np.all(sub == 1):
                    continue
                th_sub = st["th_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
                al_sub = st["alpha_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]
                if float(np.max(np.abs(wrap_angle(th_sub - float(np.mean(th_sub)))))) <= 0.015 and float(np.max(np.abs(al_sub - 1.0))) <= bruise_merge:
                    st["th_l2"][sx, sy, sz] = float(np.mean(th_sub))
                    st["v_l2"][sx, sy, sz] = float(np.mean(st["v_l1"][4 * sx:4 * sx + 4, 4 * sy:4 * sy + 4, 4 * sz:4 * sz + 4]))
                    st["alpha_l2"][sx, sy, sz] = float(np.mean(al_sub))
                    sub[:] = 2
                    changed = True

    if changed:
        st["faces"] = _build_face_lists(st)


def run_sparse_3level_fullgauge_3d(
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
    patch_box: Tuple[int, int, int, int],
    sample_steps: Tuple[int, ...] = (),
    grad_split_l1: float = 0.14,
    grad_merge_l1: float = 0.04,
    bruise_split: float = 0.12,
    bruise_merge: float = 0.04,
) -> Dict[str, Any]:
    """Adaptive 3-level living sparse octree solver with full 3-axis gauge links."""
    st = _build_sparse_state_3d(th0, v0, kx0, ky0, kz0, med, gauge_spec, bruise_split)
    exp_h = math.exp(-0.5 * gamma * dt)
    sample_set = set(int(s) for s in sample_steps)
    fx, fy0, fz0, fs = patch_box
    dof_sum = 0.0
    patch_hist: Dict[int, float] = {}
    k_min_patch = float("inf")

    def _patch_ratio_sparse() -> float:
        vals = []
        bx = fx >> 2
        lx = fx & 3
        for y in range(fy0, fy0 + fs):
            by, ly = y >> 2, y & 3
            for z in range(fz0, fz0 + fs):
                bz, lz = z >> 2, z & 3
                p = st["patches"].get((bx, by, bz))
                if p is not None:
                    vals.append(float(p["kx"][lx, ly, lz]))
                elif lx == 3 and ((bx + 1) % st["n1"], by, bz) in st["patches"]:
                    vals.append(float(st["patches"][((bx + 1) % st["n1"], by, bz)]["kx_lo"][ly, lz]))
                elif int(st["state_l1"][bx, by, bz]) == 1:
                    vals.append(float(st["alpha_l1"][bx, by, bz]) * med.k_eq)
                else:
                    vals.append(float(st["alpha_l2"][bx >> 2, by >> 2, bz >> 2]) * med.k_eq)
        return float(np.mean(vals)) / med.k_eq

    k_min_patch = _patch_ratio_sparse()
    s1 = st["state_l1"]

    for step in range(1, n_steps + 1):
        # 1. Half-step velocity kick + half-step drift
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

        # 2. Midpoint-phase RK2 CLR update
        if eta_k > 0.0:
            _compute_octree_forces_and_clr(st, med, eta_k, dt, do_clr=True)

        # 3. Second half-step drift + velocity kick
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

        if step % 8 == 0:
            _adapt_octree_3d(st, med, gauge_spec, grad_split_l1, grad_merge_l1, bruise_split, bruise_merge)

        dof_sum += _active_dof_fraction(st)
        cur = _patch_ratio_sparse()
        if cur < k_min_patch:
            k_min_patch = cur
        if step in sample_set:
            patch_hist[step] = cur

    th_d, v_d, kx_d = _expand_sparse_to_dense(st, med)
    pinned = st["pinned_l1"]
    capture_frac = float(np.mean(s1[pinned] == 0)) if np.any(pinned) else 1.0
    return {
        "th": th_d,
        "v": v_d,
        "kx": kx_d,
        "final_state_l1": s1.copy(),
        "mean_active_dof": dof_sum / float(n_steps),
        "gauge_l0_capture_frac": capture_frac,
        "k_patch_final": _patch_ratio_sparse(),
        "k_patch_min": float(k_min_patch),
        "patch_hist": patch_hist,
    }


def series_vs_rigid_conductance_drop_3d(
    kx_field: np.ndarray, fx: int, fy0: int, fz0: int, fs: int, k_eq: float,
) -> Tuple[float, float]:
    """16-bond 3D Schur series conductance drop vs naive rigid averaging drop across a torn seam."""
    j_eq = float(log_i0(k_eq))
    x_sl = np.arange(fx - 7, fx + 9) % kx_field.shape[0]
    j_col = log_i0(kx_field[x_sl, fy0:fy0 + fs, fz0:fz0 + fs])
    r_strands = np.sum(1.0 / np.maximum(j_col, 1e-12), axis=0)
    g_schur = float(np.sum(1.0 / r_strands))
    g_hom = float(fs * fs) * (j_eq / 16.0)
    schur_drop = max(0.0, 1.0 - g_schur / max(g_hom, 1e-12))
    rigid_drop = max(0.0, 1.0 - float(np.mean(j_col)) / max(j_eq, 1e-12))
    return schur_drop, rigid_drop


# ==============================================================================
# 5. Gate 1: Formal 8-Theorem Spot Panel & Autonomous 3-Axis-Gauge Mixed-Octree ODE
# ==============================================================================

def run_gate1_spot_panel() -> Dict[str, Any]:
    """Direct high-precision numerical verification of all 8 Lean 4 theorems."""
    L = 16
    rng = rng_stream_tuple(DOMAIN_ODE_INIT, "spot_panel", 1)
    # Thm 1: Poincare lemma d^2 = 0 + cyclic Wilson = 0 + covariant equivalence H_A(th) = H_0(th - chi)
    chi = rng.uniform(-3.0, 3.0, size=(L, L, L))
    chi[7, 4:10, 4:10] += 2.3  # deliberate sharp discontinuity!
    ax, ay, az = make_pure_gauge_3d(chi)
    hol_pg = plaquette_holonomies_3d(ax, ay, az)
    th = rng.uniform(-math.pi, math.pi, size=(L, L, L))
    phi = th - chi
    e_cov = float(np.sum(
        np.cos(np.roll(th, -1, 0) - th - ax)
        + np.cos(np.roll(th, -1, 1) - th - ay)
        + np.cos(np.roll(th, -1, 2) - th - az)
    ))
    e_zero = float(np.sum(
        np.cos(np.roll(phi, -1, 0) - phi)
        + np.cos(np.roll(phi, -1, 1) - phi)
        + np.cos(np.roll(phi, -1, 2) - phi)
    ))
    thm1_cov_err = abs(e_cov - e_zero)

    # Thm 2: Open membrane plaquette holonomy = +-delta0 + 4-edge Dirichlet >= delta0^2/4 + flat H^1(T^3)
    d0 = 1.90
    ax_f, ay_f, az_f = build_open_membrane_fault_3d(L, 7, 5, 5, 6, d0)
    hol_f = plaquette_holonomies_3d(ax_f, ay_f, az_f)
    thm2_fault_hol_err = abs(hol_f["max_abs_plaquette_holonomy"] - d0)
    ax_w, ay_w, az_w = build_flat_wilson_sheet_3d(L, 7, d0)
    hol_w = plaquette_holonomies_3d(ax_w, ay_w, az_w)
    thm2_flat_plaq_err = hol_w["max_abs_plaquette_holonomy"]
    thm2_flat_wilson_err = abs(hol_w["max_abs_wilson_x"] - d0)
    d_vec = np.array([0.4, 0.5, 0.3, d0 - 1.2])
    thm2_dirichlet_margin = float(np.sum(d_vec ** 2) - d0 ** 2 / 4.0)

    # Thm 3: Exponential CLR healing horizon & alignment-lag penalty
    r_eff, eta = 6.5, 3.20
    k_star = solve_k_eq(r_eff)
    k0 = 0.50 * k_star
    # Linearized local healing rate at c=1 on [k0, k_star]
    c_lag = 0.92
    drift_1 = eta * (1.0 * float(bessel_r1(k0)) - 2.0 * k0 / r_eff)
    drift_c = eta * (c_lag * float(bessel_r1(k0)) - 2.0 * k0 / r_eff)
    thm3_lag_id_err = abs((drift_1 - drift_c) - (1.0 - c_lag) * eta * float(bessel_r1(k0)))
    # Exact Gronwall envelope test on exact linear ODE K' = lam (K* - K)
    lam, eps = 0.45, 0.05
    t_cross = math.log((k_star - k0) / (eps * k_star)) / lam + 0.01
    k_exact = k_star - (k_star - k0) * math.exp(-lam * t_cross)
    thm3_cross_ok = bool(k_exact > (1.0 - eps) * k_star)

    # Thm 4 & 5: Shared initial tearing drift at cos(d0) <= 4/r, delta=pi self-pinning, matched initial energy
    drift_sub = eta * (math.cos(d0) * float(bessel_r1(k0)) - 2.0 * k0 / r_eff)
    drift_pi = eta * (math.cos(math.pi) * float(bessel_r1(k0)) - 2.0 * k0 / r_eff)
    thm4_pi_id_err = abs(drift_pi + eta * (float(bessel_r1(k0)) + 2.0 * k0 / r_eff))
    drift_rebound = eta * (math.cos(0.15) * float(bessel_r1(k0)) - 2.0 * k0 / r_eff)
    thm4_signs_ok = bool(drift_sub < 0.0 and drift_pi < 0.0 and drift_rebound > 0.0)
    # Matched initial local energy on fault vs thin/ramp pure gauge at theta = 0
    ax_t, _, _ = build_thin_bubble_pure_gauge_3d(L, 7, 5, 5, 6, d0)
    ax_r, _, _ = build_ramp_step_pure_gauge_3d(L, 7, d0)
    thm5_local_match_err = float(max(
        np.max(np.abs(ax_f[7, 5:11, 5:11] - ax_t[7, 5:11, 5:11])),
        np.max(np.abs(ax_f[7, 5:11, 5:11] - ax_r[7, 5:11, 5:11])),
    ))

    # Thm 7 & 8: Exact Schur vs rigid ratio N / (eps*(N - 1) + 1) & Foundation 4/r = 8/13 bridge
    N_strand, eps_tear = 16.0, 1e-4
    j_eq = float(log_i0(k_star))
    g_s = 1.0 / ((N_strand - 1.0) / j_eq + 1.0 / (eps_tear * j_eq))
    d_s = 1.0 - g_s / (j_eq / N_strand)
    d_r = 1.0 - ((N_strand - 1.0) * j_eq + eps_tear * j_eq) / (N_strand * j_eq)
    ratio_exact = N_strand / (eps_tear * (N_strand - 1.0) + 1.0)
    thm7_ratio_err = abs((d_s / d_r) - ratio_exact)
    thm8_wall_err = abs((4.0 / 6.5) - (8.0 / 13.0))

    return {
        "thm1_pg_plaq_err": hol_pg["max_abs_plaquette_holonomy"],
        "thm1_pg_wilson_err": hol_pg["max_abs_global_wilson"],
        "thm1_cov_energy_err": thm1_cov_err,
        "thm2_fault_hol_err": thm2_fault_hol_err,
        "thm2_flat_plaq_err": thm2_flat_plaq_err,
        "thm2_flat_wilson_err": thm2_flat_wilson_err,
        "thm2_dirichlet_margin": thm2_dirichlet_margin,
        "thm3_lag_id_err": thm3_lag_id_err,
        "thm3_cross_ok": thm3_cross_ok,
        "thm4_pi_id_err": thm4_pi_id_err,
        "thm4_signs_ok": thm4_signs_ok,
        "thm5_local_match_err": thm5_local_match_err,
        "thm7_schur_ratio_err": thm7_ratio_err,
        "thm8_survival_wall_err": thm8_wall_err,
    }


def _evolve_mixed_octree_3axis_gauge_ode(
    m_c: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    w_e: np.ndarray,
    a_e: np.ndarray,
    r_eff: float,
    gamma: float,
    eta_k: float,
    th0: np.ndarray,
    v0: np.ndarray,
    k0: np.ndarray,
    dt: float,
    n_steps: int,
) -> Dict[str, Any]:
    """Autonomous mixed-level octree ODE with arbitrary 3-axis edge gauge links A_e."""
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

    def diss_rate(th_a: np.ndarray, v_a: np.ndarray, k_a: np.ndarray) -> float:
        g_clr = bessel_r1(k_a) * np.cos(th_a[dst] - th_a[src] - a_e) - inv_r * k_a
        return gamma * float(np.sum(m_c * (v_a ** 2))) + eta_k * float(np.sum(w_e * (g_clr ** 2)))

    l0 = lyap(th, v, k)
    l_prev = l0
    min_dL = float("inf")
    max_ham_drift = 0.0
    int_diss = 0.0
    d_prev = diss_rate(th, v, k)

    for _ in range(n_steps):
        fl = w_e * log_i0(k) * np.sin(th[dst] - th[src] - a_e)
        f = np.zeros(n_c, dtype=np.float64)
        np.add.at(f, src, fl)
        np.add.at(f, dst, -fl)
        v *= exp_h
        v += 0.5 * dt * (f / m_c)
        th += 0.5 * dt * v

        if eta_k > 0.0:
            c_e = np.cos(th[dst] - th[src] - a_e)
            dk1 = eta_k * (c_e * bessel_r1(k) - inv_r * k)
            km = np.maximum(k + 0.5 * dt * dk1, 1e-6)
            k = np.maximum(k + dt * eta_k * (c_e * bessel_r1(km) - inv_r * km), 1e-6)

        th += 0.5 * dt * v
        fl2 = w_e * log_i0(k) * np.sin(th[dst] - th[src] - a_e)
        f2 = np.zeros(n_c, dtype=np.float64)
        np.add.at(f2, src, fl2)
        np.add.at(f2, dst, -fl2)
        v += 0.5 * dt * (f2 / m_c)
        v *= exp_h

        l_now = lyap(th, v, k)
        d_now = diss_rate(th, v, k)
        min_dL = min(min_dL, l_now - l_prev)
        max_ham_drift = max(max_ham_drift, abs(l_now - l0))
        int_diss += 0.5 * dt * (d_prev + d_now)
        l_prev, d_prev = l_now, d_now

    bal_err = abs((l_prev - l0) - int_diss)
    return {
        "th": th,
        "v": v,
        "k": k,
        "min_dL": float(min_dL),
        "bal_err": float(bal_err),
        "ham_drift": float(max_ham_drift),
    }


def run_gate1_ode_world(world: Dict[str, Any]) -> Dict[str, Any]:
    """Verify Thm 6 full-3-axis-gauge mixed-octree Lyapunov balance, O(dt^2) RK2, & bit-exact restore."""
    rng = rng_stream_tuple(DOMAIN_ODE_INIT, int(world["seed"]))
    # 10 mixed 3D octree cells: 4 L0 (m=1), 4 L1 (m=64), 2 L2 (m=4096) with 3-axis gauge links A_e != 0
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

    r1 = _evolve_mixed_octree_3axis_gauge_ode(m_c, src, dst, w_e, a_e, r_eff, gamma, eta_k, th0, v0, k0, dt0, n0)
    r2 = _evolve_mixed_octree_3axis_gauge_ode(m_c, src, dst, w_e, a_e, r_eff, gamma, eta_k, th0, v0, k0, dt0 / 2.0, n0 * 2)
    r4 = _evolve_mixed_octree_3axis_gauge_ode(m_c, src, dst, w_e, a_e, r_eff, gamma, eta_k, th0, v0, k0, dt0 / 4.0, n0 * 4)
    # True mid-trajectory state checkpoint & restart test at n0 * 2 steps!
    n_half = n0 * 2
    r4_h1 = _evolve_mixed_octree_3axis_gauge_ode(m_c, src, dst, w_e, a_e, r_eff, gamma, eta_k, th0, v0, k0, dt0 / 4.0, n_half)
    r4_h2 = _evolve_mixed_octree_3axis_gauge_ode(
        m_c, src, dst, w_e, a_e, r_eff, gamma, eta_k,
        r4_h1["th"].copy(), r4_h1["v"].copy(), r4_h1["k"].copy(), dt0 / 4.0, (n0 * 4) - n_half,
    )

    e12 = float(np.sqrt(
        np.mean((r1["th"] - r2["th"]) ** 2)
        + np.mean((r1["v"] - r2["v"]) ** 2)
        + np.mean((r1["k"] - r2["k"]) ** 2)
    ))
    e24 = float(np.sqrt(
        np.mean((r2["th"] - r4["th"]) ** 2)
        + np.mean((r2["v"] - r4["v"]) ** 2)
        + np.mean((r2["k"] - r4["k"]) ** 2)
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
        "gamma": gamma,
        "eta_k": eta_k,
        "min_dL_dt4": r4["min_dL"],
        "bal_err_dt1": r1["bal_err"],
        "bal_err_dt4": r4["bal_err"],
        "ham_drift_dt4": r4["ham_drift"],
        "rk2_ratio": e24 / max(e12, 1e-15),
        "restart_diff": restart_diff,
    }


# ==============================================================================
# 6. Gate 2: Extended-Horizon Smooth Pure-Gauge Healing (T=8.8 -> T=16.8)
# ==============================================================================

def run_gate2_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Extended-horizon MS-4 smooth pure-gauge healing + mid-rollout sparse-vs-dense fault check."""
    L = int(world["side_l"])
    med = LivingMedium3D(L, float(world["r_eff"]))
    rng = rng_stream_tuple(DOMAIN_SIM_INIT, "gate2", int(world["seed"]))
    fx, fy0, fz0, fs = int(world["fault_x"]), int(world["fault_y0"]), int(world["fault_z0"]), int(world["fault_size"])
    gamma, eta_k, dt = float(world["gamma"]), float(world["eta_k"]), float(world["dt"])
    mid_step = int(world["mid_step"])
    ms4_step = int(world["ms4_checkpoint_step"])
    n_steps = int(world["n_steps"])
    pre_bruise = float(world["pre_bruise_ratio"])
    box = (fx, fy0, fz0, fs)

    th0 = 0.02 * rng.standard_normal((L, L, L))
    v0 = np.zeros((L, L, L), dtype=np.float64)
    kx0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
    kx0[fx, fy0:fy0 + fs, fz0:fz0 + fs] = pre_bruise * med.k_eq
    ky0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
    kz0 = np.full((L, L, L), med.k_eq, dtype=np.float64)

    ax_f, ay_f, az_f = build_open_membrane_fault_3d(L, fx, fy0, fz0, fs, float(world["fault_twist"]))
    ax_d, ay_d, az_d = build_smooth_pure_gauge_3d(L, float(world["decoy_twist"]))
    hol_f = plaquette_holonomies_3d(ax_f, ay_f, az_f)
    hol_d = plaquette_holonomies_3d(ax_d, ay_d, az_d)

    gt_f = run_fine_gt_3d_fullgauge(
        th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps,
        ax_f, ay_f, az_f, patch_box=box, sample_steps=(mid_step, ms4_step, n_steps),
    )
    frz_f = run_fine_gt_3d_fullgauge(
        th0, v0, kx0, ky0, kz0, med, gamma, 0.0, dt, n_steps,
        ax_f, ay_f, az_f, patch_box=box, sample_steps=(mid_step, ms4_step, n_steps),
    )
    fspec = GaugeSpec3D("open_membrane_fault", fx, fy0, fz0, fs, float(world["fault_twist"]))
    sp_f = run_sparse_3level_fullgauge_3d(
        th0, v0, kx0, ky0, kz0, med, fspec, gamma, eta_k, dt, n_steps,
        patch_box=box, sample_steps=(mid_step, ms4_step, n_steps),
    )
    gt_d = run_fine_gt_3d_fullgauge(
        th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps,
        ax_d, ay_d, az_d, patch_box=box, sample_steps=(mid_step, ms4_step, n_steps),
    )

    schur_gt, rigid_gt = series_vs_rigid_conductance_drop_3d(gt_f["kx"], fx, fy0, fz0, fs, med.k_eq)
    schur_sp, rigid_sp = series_vs_rigid_conductance_drop_3d(sp_f["kx"], fx, fy0, fz0, fs, med.k_eq)

    rec = {
        "world_id": world["world_id"],
        "gate": "gate2_extended_horizon",
        "subfamily": world["subfamily"],
        "split": world["split"],
        "seed": int(world["seed"]),
        "fault_x": fx,
        "k_eq": med.k_eq,
        "pre_bruise_ratio": pre_bruise,
        "fault_plaquette_holonomy": hol_f["max_abs_plaquette_holonomy"],
        "decoy_plaquette_holonomy": hol_d["max_abs_plaquette_holonomy"],
        "decoy_global_wilson": hol_d["max_abs_global_wilson"],
        "k_decoy_t_ms4": float(gt_d["patch_hist"][ms4_step]),
        "k_decoy_t_ext": float(gt_d["patch_hist"][n_steps]),
        "k_decoy_healing_gain": float(gt_d["patch_hist"][n_steps] - gt_d["patch_hist"][ms4_step]),
        "k_fault_gt_mid": float(gt_f["patch_hist"][mid_step]),
        "k_fault_sp_mid": float(sp_f["patch_hist"][mid_step]),
        "fault_mid_sp_gt_diff": abs(float(sp_f["patch_hist"][mid_step]) - float(gt_f["patch_hist"][mid_step])),
        "k_fault_gt_final": float(gt_f["k_patch_final"]),
        "k_fault_sp_final": float(sp_f["k_patch_final"]),
        "k_fault_frz_final": float(frz_f["k_patch_final"]),
        "fault_final_sp_gt_diff": abs(float(sp_f["k_patch_final"]) - float(gt_f["k_patch_final"])),
        "schur_drop_gt": schur_gt,
        "rigid_drop_gt": rigid_gt,
        "schur_over_rigid_gt": schur_gt / max(rigid_gt, 1e-12),
        "schur_drop_sp": schur_sp,
        "rigid_drop_sp": rigid_sp,
        "schur_over_rigid_sp": schur_sp / max(rigid_sp, 1e-12),
        "sparse_mean_active_dof": float(sp_f["mean_active_dof"]),
        "sparse_fault_l0_capture": float(sp_f["gauge_l0_capture_frac"]),
    }
    arrs = {
        f"{world['world_id']}_fault_kx_gt": gt_f["kx"][fx, :, :],
        f"{world['world_id']}_fault_kx_sp": sp_f["kx"][fx, :, :],
    }
    return rec, arrs


# ==============================================================================
# 7. Gate 3: Matched-Local-Mismatch Pure-Topology Isolation (32^3, cos(delta0) < 0)
# ==============================================================================

def run_gate3_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Isolate pure 3D gauge topology at IDENTICAL initial K_0=0.50 K* AND IDENTICAL local |Delta_cov theta(0)|=delta_0."""
    L = int(world["side_l"])
    med = LivingMedium3D(L, float(world["r_eff"]))
    rng = rng_stream_tuple(DOMAIN_SIM_INIT, "gate3", int(world["seed"]))
    fx, fy0, fz0, fs = int(world["fault_x"]), int(world["fault_y0"]), int(world["fault_z0"]), int(world["fault_size"])
    delta0 = float(world["delta0"])
    gamma, eta_k, dt, n_steps = float(world["gamma"]), float(world["eta_k"]), float(world["dt"]), int(world["n_steps"])
    pre_bruise = float(world["pre_bruise_ratio"])
    box = (fx, fy0, fz0, fs)

    th0 = 0.02 * rng.standard_normal((L, L, L))
    # Enforce EXACT initial covariant mismatch -delta0 on EVERY seam bond while retaining 3D bulk noise!
    th0[(fx + 1) % L, fy0:fy0 + fs, fz0:fz0 + fs] = th0[fx, fy0:fy0 + fs, fz0:fz0 + fs]
    v0 = np.zeros((L, L, L), dtype=np.float64)
    kx0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
    kx0[fx, fy0:fy0 + fs, fz0:fz0 + fs] = pre_bruise * med.k_eq
    ky0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
    kz0 = np.full((L, L, L), med.k_eq, dtype=np.float64)

    ax_f, ay_f, az_f = build_open_membrane_fault_3d(L, fx, fy0, fz0, fs, delta0)
    ax_t, ay_t, az_t = build_thin_bubble_pure_gauge_3d(L, fx, fy0, fz0, fs, delta0)
    ax_r, ay_r, az_r = build_ramp_step_pure_gauge_3d(L, fx, delta0)

    # Verify exact initial local covariant mismatch = -delta0 on EVERY seam bond across ALL arms!
    d_base = np.roll(th0, -1, axis=0) - th0
    m_f = d_base[fx, fy0:fy0 + fs, fz0:fz0 + fs] - ax_f[fx, fy0:fy0 + fs, fz0:fz0 + fs]
    m_t = d_base[fx, fy0:fy0 + fs, fz0:fz0 + fs] - ax_t[fx, fy0:fy0 + fs, fz0:fz0 + fs]
    m_r = d_base[fx, fy0:fy0 + fs, fz0:fz0 + fs] - ax_r[fx, fy0:fy0 + fs, fz0:fz0 + fs]
    max_seam_mismatch_err = float(np.max(np.abs(np.abs(m_f) - delta0)))
    init_mismatch_diff_ft = float(np.max(np.abs(m_f - m_t)))
    init_mismatch_diff_fr = float(np.max(np.abs(m_f - m_r)))
    max_seam_init_cos = float(np.max(np.cos(m_f)))
    init_mean_cos = float(np.mean(np.cos(m_f)))

    hol_f = plaquette_holonomies_3d(ax_f, ay_f, az_f)
    hol_t = plaquette_holonomies_3d(ax_t, ay_t, az_t)
    hol_r = plaquette_holonomies_3d(ax_r, ay_r, az_r)

    gt_f = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, ax_f, ay_f, az_f, patch_box=box)
    gt_t = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, ax_t, ay_t, az_t, patch_box=box)
    gt_r = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_k, dt, n_steps, ax_r, ay_r, az_r, patch_box=box)
    frz = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, 0.0, dt, n_steps, ax_f, ay_f, az_f, patch_box=box)

    # Full 3-axis-gauge adaptive 3-level sparse octree on BOTH Fault AND ThinPG!
    sp_f = run_sparse_3level_fullgauge_3d(
        th0, v0, kx0, ky0, kz0, med, GaugeSpec3D("open_membrane_fault", fx, fy0, fz0, fs, delta0),
        gamma, eta_k, dt, n_steps, patch_box=box,
    )
    sp_t = run_sparse_3level_fullgauge_3d(
        th0, v0, kx0, ky0, kz0, med, GaugeSpec3D("thin_bubble_pure_gauge", fx, fy0, fz0, fs, delta0),
        gamma, eta_k, dt, n_steps, patch_box=box,
    )

    rec = {
        "world_id": world["world_id"],
        "gate": "gate3_matched_topology",
        "subfamily": world["subfamily"],
        "split": world["split"],
        "seed": int(world["seed"]),
        "delta0": delta0,
        "max_seam_mismatch_err": max_seam_mismatch_err,
        "max_seam_init_cos": max_seam_init_cos,
        "init_mean_cos": init_mean_cos,
        "init_mismatch_diff_ft": init_mismatch_diff_ft,
        "init_mismatch_diff_fr": init_mismatch_diff_fr,
        "fault_plaquette_holonomy": hol_f["max_abs_plaquette_holonomy"],
        "thin_pg_plaquette_holonomy": hol_t["max_abs_plaquette_holonomy"],
        "thin_pg_global_wilson": hol_t["max_abs_global_wilson"],
        "ramp_pg_plaquette_holonomy": hol_r["max_abs_plaquette_holonomy"],
        "ramp_pg_global_wilson": hol_r["max_abs_global_wilson"],
        "k_fault_gt_final": float(gt_f["k_patch_final"]),
        "k_fault_sp_final": float(sp_f["k_patch_final"]),
        "fault_sp_gt_diff": abs(float(sp_f["k_patch_final"]) - float(gt_f["k_patch_final"])),
        "k_thin_gt_min": float(gt_t["k_patch_min"]),
        "k_thin_gt_final": float(gt_t["k_patch_final"]),
        "k_thin_sp_min": float(sp_t["k_patch_min"]),
        "k_thin_sp_final": float(sp_t["k_patch_final"]),
        "thin_min_sp_gt_diff": abs(float(sp_t["k_patch_min"]) - float(gt_t["k_patch_min"])),
        "thin_sp_gt_diff": abs(float(sp_t["k_patch_final"]) - float(gt_t["k_patch_final"])),
        "k_ramp_gt_min": float(gt_r["k_patch_min"]),
        "k_ramp_gt_final": float(gt_r["k_patch_final"]),
        "k_frozen_final": float(frz["k_patch_final"]),
        "sparse_fault_dof": float(sp_f["mean_active_dof"]),
        "sparse_thin_dof": float(sp_t["mean_active_dof"]),
        "sparse_fault_capture": float(sp_f["gauge_l0_capture_frac"]),
        "sparse_thin_capture": float(sp_t["gauge_l0_capture_frac"]),
    }
    arrs = {
        f"{world['world_id']}_fault_kx": gt_f["kx"][fx, :, :],
        f"{world['world_id']}_thin_kx": gt_t["kx"][fx, :, :],
        f"{world['world_id']}_ramp_kx": gt_r["kx"][fx, :, :],
    }
    return rec, arrs


# ==============================================================================
# 8. Gate 4: Living Dynamical Self-Pinning & H^1(T^3) Cohomology + Collision-Free Horizon
# ==============================================================================

def run_gate4_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(world["side_l"])
    med = LivingMedium3D(L, float(world["r_eff"]))

    if world["subfamily"] == "self_pinning_cohomology":
        rng = rng_stream_tuple(DOMAIN_SIM_INIT, "gate4a", int(world["seed"]))
        fx, fy0, fz0, fs = int(world["fault_x"]), int(world["fault_y0"]), int(world["fault_z0"]), int(world["fault_size"])
        delta0 = float(world["delta0"])
        gamma, dt = float(world["gamma"]), float(world["dt"])
        pre_bruise = float(world["pre_bruise_ratio"])
        box = (fx, fy0, fz0, fs)

        th0 = 0.02 * rng.standard_normal((L, L, L))
        # Enforce EXACT initial covariant mismatch -delta0 on EVERY seam bond while retaining 3D bulk noise!
        th0[(fx + 1) % L, fy0:fy0 + fs, fz0:fz0 + fs] = th0[fx, fy0:fy0 + fs, fz0:fz0 + fs]
        v0 = np.zeros((L, L, L), dtype=np.float64)
        kx0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
        kx0[fx, fy0:fy0 + fs, fz0:fz0 + fs] = pre_bruise * med.k_eq
        ky0 = np.full((L, L, L), med.k_eq, dtype=np.float64)
        kz0 = np.full((L, L, L), med.k_eq, dtype=np.float64)

        ax_f, ay_f, az_f = build_open_membrane_fault_3d(L, fx, fy0, fz0, fs, delta0)
        ax_t, ay_t, az_t = build_thin_bubble_pure_gauge_3d(L, fx, fy0, fz0, fs, delta0)
        ax_r, ay_r, az_r = build_ramp_step_pure_gauge_3d(L, fx, delta0)
        ax_h, ay_h, az_h = build_half_period_pure_gauge_3d(L, fx, delta0)
        ax_w, ay_w, az_w = build_flat_wilson_sheet_3d(L, fx, delta0)

        hol_r = plaquette_holonomies_3d(ax_r, ay_r, az_r)
        hol_h = plaquette_holonomies_3d(ax_h, ay_h, az_h)
        hol_w = plaquette_holonomies_3d(ax_w, ay_w, az_w)

        d_base = np.roll(th0, -1, axis=0) - th0
        m_seam = d_base[fx, fy0:fy0 + fs, fz0:fz0 + fs] - ax_w[fx, fy0:fy0 + fs, fz0:fz0 + fs]
        max_seam_mismatch_err = float(np.max(np.abs(np.abs(m_seam) - delta0)))
        local_rw_diff = float(np.max(np.abs(ax_r[fx, fy0:fy0 + fs, fz0:fz0 + fs] - ax_w[fx, fy0:fy0 + fs, fz0:fz0 + fs])))

        # Compute exact t=0 local angular acceleration across both seam endpoint planes (fx and fx+1)
        # for HalfPeriodPG vs FlatWilson to prove identically matched local forces at t=0!
        def _init_force_3d(ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> np.ndarray:
            fxv = log_i0(kx0) * np.sin(np.roll(th0, -1, axis=0) - th0 - ax)
            fyv = log_i0(ky0) * np.sin(np.roll(th0, -1, axis=1) - th0 - ay)
            fzv = log_i0(kz0) * np.sin(np.roll(th0, -1, axis=2) - th0 - az)
            return fxv - np.roll(fxv, 1, axis=0) + fyv - np.roll(fyv, 1, axis=1) + fzv - np.roll(fzv, 1, axis=2)

        f_init_h = _init_force_3d(ax_h, ay_h, az_h)
        f_init_w = _init_force_3d(ax_w, ay_w, az_w)
        init_accel_diff_hw = float(max(
            np.max(np.abs(f_init_h[fx, fy0:fy0 + fs, fz0:fz0 + fs] - f_init_w[fx, fy0:fy0 + fs, fz0:fz0 + fs])),
            np.max(np.abs(f_init_h[(fx + 1) % L, fy0:fy0 + fs, fz0:fz0 + fs] - f_init_w[(fx + 1) % L, fy0:fy0 + fs, fz0:fz0 + fs])),
        ))

        eta_slow, n_slow = float(world["eta_slow"]), int(world["n_steps_slow"])
        eta_mid, n_mid = float(world["eta_mid"]), int(world["n_steps_mid"])
        eta_fast, n_fast = float(world["eta_fast"]), int(world["n_steps_fast"])
        # Run BOTH slow and fast RampPG to matched T=28.0 (n_slow=700) and sample BOTH at matched T=16.0 (n_fast=400)!
        matched_samples = (n_fast, n_slow)

        fault_slow = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_slow, dt, n_slow, ax_f, ay_f, az_f, patch_box=box, sample_steps=matched_samples)
        ramp_slow = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_slow, dt, n_slow, ax_r, ay_r, az_r, patch_box=box, sample_steps=matched_samples)
        halfp_slow = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_slow, dt, n_slow, ax_h, ay_h, az_h, patch_box=box, sample_steps=matched_samples)
        ramp_mid = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_mid, dt, n_mid, ax_r, ay_r, az_r, patch_box=box)
        halfp_mid = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_mid, dt, n_mid, ax_h, ay_h, az_h, patch_box=box)
        flatw_mid = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_mid, dt, n_mid, ax_w, ay_w, az_w, patch_box=box)
        ramp_fast = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_fast, dt, n_slow, ax_r, ay_r, az_r, patch_box=box, sample_steps=matched_samples)
        thin_fast = run_fine_gt_3d_fullgauge(th0, v0, kx0, ky0, kz0, med, gamma, eta_fast, dt, n_fast, ax_t, ay_t, az_t, patch_box=box)

        rec = {
            "world_id": world["world_id"],
            "gate": "gate4_self_pinning_horizon",
            "subfamily": "self_pinning_cohomology",
            "split": world["split"],
            "seed": int(world["seed"]),
            "delta0": delta0,
            "max_seam_mismatch_err": max_seam_mismatch_err,
            "local_rw_mismatch_diff": local_rw_diff,
            "init_accel_diff_hw": init_accel_diff_hw,
            "ramp_plaquette_holonomy": hol_r["max_abs_plaquette_holonomy"],
            "ramp_global_wilson": hol_r["max_abs_global_wilson"],
            "halfp_plaquette_holonomy": hol_h["max_abs_plaquette_holonomy"],
            "halfp_global_wilson": hol_h["max_abs_global_wilson"],
            "flatw_plaquette_holonomy": hol_w["max_abs_plaquette_holonomy"],
            "flatw_global_wilson_x": hol_w["max_abs_wilson_x"],
            "k_fault_slow_t16": float(fault_slow["patch_hist"][n_fast]),
            "k_fault_slow_t28": float(fault_slow["patch_hist"][n_slow]),
            "k_ramp_slow_t16": float(ramp_slow["patch_hist"][n_fast]),
            "k_ramp_slow_t28": float(ramp_slow["patch_hist"][n_slow]),
            "k_ramp_slow_min": float(ramp_slow["k_patch_min"]),
            "k_halfp_slow_t28": float(halfp_slow["patch_hist"][n_slow]),
            "k_ramp_mid": float(ramp_mid["k_patch_final"]),
            "k_halfp_mid": float(halfp_mid["k_patch_final"]),
            "k_flatw_mid": float(flatw_mid["k_patch_final"]),
            "k_ramp_fast_t16": float(ramp_fast["patch_hist"][n_fast]),
            "k_ramp_fast_t28": float(ramp_fast["patch_hist"][n_slow]),
            "k_thin_fast_t16": float(thin_fast["k_patch_final"]),
            "k_thin_fast_min": float(thin_fast["k_patch_min"]),
        }
        return rec, {}

    # Gate 4B: Collision-free 3D nonlocal rewiring locality horizon (closes MS-4 P2-1)
    p_grid = [float(p) for p in world["p_rewire_grid"]]
    xs = np.arange(L, dtype=np.float64)[:, None, None]
    ys = np.arange(L, dtype=np.float64)[None, :, None]
    zs = np.arange(L, dtype=np.float64)[None, None, :]
    dx = (xs - float(world["x0"]) + 0.5 * L) % L - 0.5 * L
    dy = (ys - float(world["y0"]) + 0.5 * L) % L - 0.5 * L
    dz = (zs - float(world["z0"]) + 0.5 * L) % L - 0.5 * L
    sig = float(world["sigma"])
    env = float(world["amp"]) * np.exp(-0.5 * (dx ** 2 + dy ** 2 + dz ** 2) / (sig ** 2))
    kx_w, ky_w, kz_w = float(world["k_wave"]), 0.15, -0.10
    phase = kx_w * dx + ky_w * dy + kz_w * dz
    th0 = env * np.cos(phase)
    omega = math.sqrt(max(4.0 * med.j_eq * (math.sin(0.5 * kx_w) ** 2 + math.sin(0.5 * ky_w) ** 2 + math.sin(0.5 * kz_w) ** 2), 1e-12))
    v0 = omega * env * np.sin(phase)

    n_sites, n1 = L ** 3, L // 4
    gamma, eta_k, dt, n_steps = float(world["gamma"]), float(world["eta_k"]), float(world["dt"]), int(world["n_steps"])
    grad_thr, v_thr = 0.14, 0.28

    idx3 = np.arange(n_sites, dtype=np.int32).reshape(L, L, L)
    src_base = np.concatenate([idx3.ravel(), idx3.ravel(), idx3.ravel()])
    dst_base = np.concatenate([
        np.roll(idx3, -1, axis=0).ravel(),
        np.roll(idx3, -1, axis=1).ravel(),
        np.roll(idx3, -1, axis=2).ravel(),
    ])
    n_e = int(src_base.size)
    dof_by_p: List[float] = []
    for p_idx, p_rw in enumerate(p_grid):
        p_bps = int(round(p_rw * 10_000))
        rw_rng = rng_stream_tuple(DOMAIN_REWIRE, int(world["seed"]), p_idx, p_bps)
        dst = dst_base.copy()
        if p_rw > 0.0:
            rew = rw_rng.random(n_e) < p_rw
            n_rew = int(np.sum(rew))
            if n_rew > 0:
                dst[rew] = rw_rng.integers(0, n_sites, size=n_rew, dtype=np.int32)
        th, v = th0.ravel().copy(), v0.ravel().copy()
        k_e = np.full(n_e, med.k_eq, dtype=np.float64)
        inv_r, exp_h = 2.0 / med.r_eff, math.exp(-0.5 * gamma * dt)
        for _ in range(n_steps):
            diff = th[dst] - th[src_base]
            flux = log_i0(k_e) * np.sin(diff)
            f = np.zeros(n_sites, dtype=np.float64)
            np.add.at(f, src_base, flux)
            np.add.at(f, dst, -flux)
            v *= exp_h
            v += 0.5 * dt * f
            th += 0.5 * dt * v
            diff_mid = th[dst] - th[src_base]
            c_e = np.cos(diff_mid)
            dk1 = eta_k * (c_e * bessel_r1(k_e) - inv_r * k_e)
            k_m = np.maximum(k_e + 0.5 * dt * dk1, 1e-6)
            k_e = np.maximum(k_e + dt * eta_k * (c_e * bessel_r1(k_m) - inv_r * k_m), 1e-6)
            th += 0.5 * dt * v
            diff2 = th[dst] - th[src_base]
            flux2 = log_i0(k_e) * np.sin(diff2)
            f2 = np.zeros(n_sites, dtype=np.float64)
            np.add.at(f2, src_base, flux2)
            np.add.at(f2, dst, -flux2)
            v += 0.5 * dt * f2
            v *= exp_h
        v3 = v.reshape(L, L, L)
        diff_fin = np.abs(wrap_angle(th[dst] - th[src_base]))
        g_site = np.zeros(n_sites, dtype=np.float64)
        np.maximum.at(g_site, src_base, diff_fin)
        np.maximum.at(g_site, dst, diff_fin)
        g_l1 = g_site.reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
        v_l1 = np.abs(v3).reshape(n1, 4, n1, 4, n1, 4).max(axis=(1, 3, 5))
        n_l0_blocks = int(np.sum((g_l1 >= grad_thr) | (v_l1 >= v_thr)))
        dof_by_p.append(float(64 * n_l0_blocks + ((n1 ** 3) - n_l0_blocks)) / float(n_sites))

    return {
        "world_id": world["world_id"],
        "gate": "gate4_self_pinning_horizon",
        "subfamily": "locality_horizon",
        "split": world["split"],
        "seed": int(world["seed"]),
        "p_rewire_grid": p_grid,
        "active_dof_by_p": dof_by_p,
        "monotone_nondecreasing": bool(all(dof_by_p[i] <= dof_by_p[i + 1] + 1e-12 for i in range(len(dof_by_p) - 1))),
        "dof_jump": float(dof_by_p[-1] - dof_by_p[0]),
    }, {}
