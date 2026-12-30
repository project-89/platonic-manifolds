"""Pure-physics sparse 3-level recursive living CliffordCLR wave & heterogeneous handoff engine (MS-3).

Zero neural networks, zero backpropagation, zero trained weights. All dynamics evolve strictly
under the second-order inertial U(1) lattice + unified alignment-coupled CliffordCLR law:
    d(theta_c)/dt = v_c
    m_c * d(v_c)/dt + gamma * m_c * v_c = sum_e sgn(c, e) * w_e * g_eff(e) * sin(theta_dst - theta_src)
    d(K_e)/dt = eta_k * (c_e * R_1(K_e) - 2 * K_e / r_eff(e))
integrated via a 2nd-order exponential-damping Velocity-Verlet Strang + midpoint RK2 CLR scheme
(exact symplectic and time-reversible in the undamped frozen limit) on a TRUE sparse active-cell /
active-edge 3-level 2:1-graded tree (L0: 1x1, L1: 4x4, L2: 16x16) with zero LxL dense allocation
during adaptive time-stepping, exact multi-level Newton's 3rd law momentum conservation, and
stiffness-weighted heterogeneous 2D Kirchhoff harmonic lifting.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.special import i0e, i1e

from experiments.multiscale_living_coupling.recursive_multilevel_handoff.worlds import (
    DOMAIN_SIM_INIT,
    rng_stream,
)

# ---------------------------------------------------------------------------
# 1. Exact CliffordCLR, Multi-Level Conductance, & Weighted 2D Kirchhoff Primitives
# ---------------------------------------------------------------------------

CELL_WIDTH_BY_LVL = np.array([1, 4, 16], dtype=np.int32)
CELL_MASS_MULT_BY_LVL = np.array([1.0, 16.0, 256.0], dtype=np.float64)
HALF_LEN_BY_LVL = np.array([0.0, 1.5, 7.5], dtype=np.float64)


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
        step = f / df
        k_next = max(k - step, 1e-8)
        if abs(k_next - k) <= 1e-14 * max(1.0, k_next):
            k = k_next
            break
        k = k_next
    if c == 1.0:
        _KEQ_CACHE[round(float(r_eff), 10)] = float(k)
    return float(k)


def multilevel_conductance(s_p: Any, s_q: Any, j_p: Any, j_seam: Any, j_q: Any) -> Any:
    """Exact recursive multi-level heterogeneous Kirchhoff series conductance per strand (Lean Thm 1)."""
    return 1.0 / (
        (s_p - 1.0) / np.maximum(2.0 * j_p, 1e-12)
        + 1.0 / np.maximum(j_seam, 1e-12)
        + (s_q - 1.0) / np.maximum(2.0 * j_q, 1e-12)
    )


def _precompute_uniform_lift_operator(b: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Exact arithmetic-zero-mode-conserving 2D uniform discrete Dirichlet harmonic lift (b x b)."""
    n = b * b
    lmat = np.zeros((n, n), dtype=np.float64)
    bmat = np.zeros((n, 4 * b), dtype=np.float64)
    for iy in range(b):
        for ix in range(b):
            p = iy * b + ix
            lmat[p, p] = 4.0
            if ix > 0:
                lmat[p, p - 1] = -1.0
            else:
                bmat[p, iy] += 1.0
            if ix < b - 1:
                lmat[p, p + 1] = -1.0
            else:
                bmat[p, b + iy] += 1.0
            if iy > 0:
                lmat[p, p - b] = -1.0
            else:
                bmat[p, 2 * b + ix] += 1.0
            if iy < b - 1:
                lmat[p, p + b] = -1.0
            else:
                bmat[p, 3 * b + ix] += 1.0
    linv = np.linalg.inv(lmat)
    ones = np.ones(n, dtype=np.float64)
    z = linv @ ones
    z = z / float(np.mean(z))
    return linv @ bmat, z


_LIFT_OP_B4, _LIFT_ZERO_B4 = _precompute_uniform_lift_operator(4)


def weighted_kirchhoff_lift_4x4(
    center: float,
    bl: np.ndarray,
    br: np.ndarray,
    bu: np.ndarray,
    bd: np.ndarray,
    jx_in: np.ndarray,
    jy_in: np.ndarray,
    jx_l: np.ndarray,
    jx_r: np.ndarray,
    jy_u: np.ndarray,
    jy_d: np.ndarray,
    is_angle: bool,
    use_weighted: bool = True,
) -> np.ndarray:
    """Exact zero-mode-conserving 2D discrete Kirchhoff harmonic lift on a 4x4 patch.

    When `use_weighted=True` and stiffnesses vary across the patch (heterogeneous interface), solves
    the exact 17x17 weighted elliptic saddle-point KKT system minimizing heterogeneous elastic energy
    subject to exact mean conservation sum(u) == 0 (Lean Theorems 4 & 5). When uniform or
    `use_weighted=False`, uses the precomputed exact unweighted operator `_LIFT_OP_B4`.
    """
    if is_angle:
        bl_r = wrap_angle(bl - center)
        br_r = wrap_angle(br - center)
        bu_r = wrap_angle(bu - center)
        bd_r = wrap_angle(bd - center)
    else:
        bl_r = bl - center
        br_r = br - center
        bu_r = bu - center
        bd_r = bd - center

    if use_weighted:
        j_min = min(
            float(np.min(jx_in)),
            float(np.min(jy_in)),
            float(np.min(jx_l)),
            float(np.min(jx_r)),
            float(np.min(jy_u)),
            float(np.min(jy_d)),
        )
        j_max = max(
            float(np.max(jx_in)),
            float(np.max(jy_in)),
            float(np.max(jx_l)),
            float(np.max(jx_r)),
            float(np.max(jy_u)),
            float(np.max(jy_d)),
        )
        if j_max > j_min * (1.0 + 1e-12):
            a_kkt = np.zeros((17, 17), dtype=np.float64)
            rhs = np.zeros(17, dtype=np.float64)
            for iy in range(4):
                for ix in range(4):
                    p = iy * 4 + ix
                    diag = 0.0
                    # Left
                    jl = float(jx_in[iy, ix - 1]) if ix > 0 else float(jx_l[iy])
                    diag += jl
                    if ix > 0:
                        a_kkt[p, p - 1] = -jl
                    else:
                        rhs[p] += jl * float(bl_r[iy])
                    # Right
                    jr = float(jx_in[iy, ix]) if ix < 3 else float(jx_r[iy])
                    diag += jr
                    if ix < 3:
                        a_kkt[p, p + 1] = -jr
                    else:
                        rhs[p] += jr * float(br_r[iy])
                    # Up
                    ju = float(jy_in[iy - 1, ix]) if iy > 0 else float(jy_u[ix])
                    diag += ju
                    if iy > 0:
                        a_kkt[p, p - 4] = -ju
                    else:
                        rhs[p] += ju * float(bu_r[ix])
                    # Down
                    jd = float(jy_in[iy, ix]) if iy < 3 else float(jy_d[ix])
                    diag += jd
                    if iy < 3:
                        a_kkt[p, p + 4] = -jd
                    else:
                        rhs[p] += jd * float(bd_r[ix])
                    a_kkt[p, p] = diag
                    a_kkt[p, 16] = 1.0
                    a_kkt[16, p] = 1.0
            sol = np.linalg.solve(a_kkt, rhs)
            return center + sol[:16].reshape(4, 4)

    bdry_rel = np.concatenate([bl_r, br_r, bu_r, bd_r])
    rel_h = _LIFT_OP_B4 @ bdry_rel
    rel_c = rel_h - float(np.mean(rel_h)) * _LIFT_ZERO_B4
    return center + rel_c.reshape(4, 4)


def weighted_kkt_residual_4x4(
    center: float,
    patch: np.ndarray,
    bl: np.ndarray,
    br: np.ndarray,
    bu: np.ndarray,
    bd: np.ndarray,
    jx_in: np.ndarray,
    jy_in: np.ndarray,
    jx_l: np.ndarray,
    jx_r: np.ndarray,
    jy_u: np.ndarray,
    jy_d: np.ndarray,
    is_angle: bool,
) -> float:
    """Exact max KKT stationarity + mean-conservation residual for weighted heterogeneous 4x4 lift."""
    u = patch - center
    bl_r = wrap_angle(bl - center) if is_angle else (bl - center)
    br_r = wrap_angle(br - center) if is_angle else (br - center)
    bu_r = wrap_angle(bu - center) if is_angle else (bu - center)
    bd_r = wrap_angle(bd - center) if is_angle else (bd - center)
    div = np.empty((4, 4), dtype=np.float64)
    for iy in range(4):
        for ix in range(4):
            jl = float(jx_in[iy, ix - 1]) if ix > 0 else float(jx_l[iy])
            jr = float(jx_in[iy, ix]) if ix < 3 else float(jx_r[iy])
            ju = float(jy_in[iy - 1, ix]) if iy > 0 else float(jy_u[ix])
            jd = float(jy_in[iy, ix]) if iy < 3 else float(jy_d[ix])
            nl = u[iy, ix - 1] if ix > 0 else bl_r[iy]
            nr = u[iy, ix + 1] if ix < 3 else br_r[iy]
            nu = u[iy - 1, ix] if iy > 0 else bu_r[ix]
            nd = u[iy + 1, ix] if iy < 3 else bd_r[ix]
            div[iy, ix] = jl * (u[iy, ix] - nl) + jr * (u[iy, ix] - nr) + ju * (u[iy, ix] - nu) + jd * (u[iy, ix] - nd)
    return max(float(np.max(np.abs(div - float(np.mean(div))))), abs(float(np.mean(u))))


def weighted_xy_energy_4x4(
    patch: np.ndarray,
    bl: np.ndarray,
    br: np.ndarray,
    bu: np.ndarray,
    bd: np.ndarray,
    jx_in: np.ndarray,
    jy_in: np.ndarray,
    jx_l: np.ndarray,
    jx_r: np.ndarray,
    jy_u: np.ndarray,
    jy_d: np.ndarray,
) -> float:
    """Exact heterogeneous nonlinear XY energy of a 4x4 patch including its 16 boundary bonds."""
    return (
        float(np.sum(jx_in * (1.0 - np.cos(patch[:, 1:] - patch[:, :-1]))))
        + float(np.sum(jy_in * (1.0 - np.cos(patch[1:, :] - patch[:-1, :]))))
        + float(np.sum(jx_l * (1.0 - np.cos(patch[:, 0] - bl))))
        + float(np.sum(jx_r * (1.0 - np.cos(br - patch[:, -1]))))
        + float(np.sum(jy_u * (1.0 - np.cos(patch[0, :] - bu))))
        + float(np.sum(jy_d * (1.0 - np.cos(bd - patch[-1, :]))))
    )


# ---------------------------------------------------------------------------
# 2. Analytic Heterogeneous Living Medium (Zero LxL Dense Storage in Adaptive Engine)
# ---------------------------------------------------------------------------


class LivingMedium:
    """Analytic spatially heterogeneous living CliffordCLR coordination field r_eff(x, y).

    Stores only scalar geometry parameters (~100 bytes), never dense LxL arrays inside the
    adaptive tree engine. Generates local 4x4 / 16x16 mean bond coordinations on demand.
    """

    def __init__(
        self,
        side_l: int,
        kind: str = "uniform",
        r_fast: float = 14.5,
        r_slow: float = 14.5,
        interface_x: int = -1,
        lens_cx: float = 76.0,
        lens_cy: float = 64.0,
        lens_r: float = 20.0,
    ) -> None:
        self.side_l = int(side_l)
        self.kind = str(kind)
        self.r_fast = float(r_fast)
        self.r_slow = float(r_slow)
        self.interface_x = int(interface_x)
        self.lens_cx = float(lens_cx)
        self.lens_cy = float(lens_cy)
        self.lens_r = float(lens_r)
        self.k_eq_fast = find_u1_clr_equilibrium(self.r_fast, 1.0)
        self.k_eq_slow = find_u1_clr_equilibrium(self.r_slow, 1.0)
        self.j_eq_fast = float(log_i0(self.k_eq_fast))
        self.j_eq_slow = float(log_i0(self.k_eq_slow))
        self.is_uniform = (self.kind == "uniform") or (abs(self.r_fast - self.r_slow) <= 1e-12)
        self._k_eq_mid = find_u1_clr_equilibrium(0.5 * (self.r_fast + self.r_slow), 1.0)

    def site_r(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        if self.is_uniform:
            return np.full(np.broadcast_shapes(np.shape(y), np.shape(x)), self.r_fast, dtype=np.float64)
        if self.kind == "slab":
            return np.where((x % self.side_l) < self.interface_x, self.r_fast, self.r_slow)
        # Circular high-index slow lens embedded in fast host medium
        dx = ((x % self.side_l) - self.lens_cx + 0.5 * self.side_l) % self.side_l - 0.5 * self.side_l
        dy = ((y % self.side_l) - self.lens_cy + 0.5 * self.side_l) % self.side_l - 0.5 * self.side_l
        return np.where((dx * dx + dy * dy) <= self.lens_r * self.lens_r, self.r_slow, self.r_fast)

    def bond_r_x(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        if self.is_uniform:
            return np.full(np.broadcast_shapes(np.shape(y), np.shape(x)), self.r_fast, dtype=np.float64)
        return 0.5 * (self.site_r(y, x) + self.site_r(y, (x + 1) % self.side_l))

    def bond_r_y(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        if self.is_uniform:
            return np.full(np.broadcast_shapes(np.shape(y), np.shape(x)), self.r_fast, dtype=np.float64)
        return 0.5 * (self.site_r(y, x) + self.site_r((y + 1) % self.side_l, x))

    def k_eq_approx_array(self, r_arr: np.ndarray) -> np.ndarray:
        """Exact fast vectorized equilibrium K_eq(r) for discrete/interpolated local r_eff."""
        if self.is_uniform:
            return np.full_like(r_arr, self.k_eq_fast, dtype=np.float64)
        r_mid = 0.5 * (self.r_fast + self.r_slow)
        m_fast = np.abs(r_arr - self.r_fast) <= 1e-12
        m_slow = np.abs(r_arr - self.r_slow) <= 1e-12
        m_mid = np.abs(r_arr - r_mid) <= 1e-12
        if bool(np.all(m_fast | m_slow | m_mid)):
            return np.where(m_fast, self.k_eq_fast, np.where(m_slow, self.k_eq_slow, self._k_eq_mid))
        out = np.where(m_fast, self.k_eq_fast, np.where(m_slow, self.k_eq_slow, self._k_eq_mid))
        rem = ~(m_fast | m_slow | m_mid)
        for idx in np.flatnonzero(rem):
            out.ravel()[idx] = find_u1_clr_equilibrium(float(r_arr.ravel()[idx]), 1.0)
        return out

    def cell_interior_r(self, y0: int, x0: int, width: int) -> Tuple[float, float]:
        if self.is_uniform:
            return self.r_fast, self.r_fast
        if self.kind == "slab":
            ix = self.interface_x
            if width <= 1:
                xr = (x0 + 1) % self.side_l
                rx = 0.5 * ((self.r_fast if x0 < ix else self.r_slow) + (self.r_fast if xr < ix else self.r_slow))
                ry = self.r_fast if x0 < ix else self.r_slow
                return rx, ry
            # Exact O(1) closed-form interior average on [x0, x0 + width)
            if x0 + width <= ix:
                return self.r_fast, self.r_fast
            if x0 >= ix:
                return self.r_slow, self.r_slow
            n_fast_cols = ix - x0
            n_slow_cols = width - n_fast_cols
            ry = (n_fast_cols * self.r_fast + n_slow_cols * self.r_slow) / float(width)
            # Horizontal interior bonds: (n_fast_cols - 1) fast, 1 interface mid, (n_slow_cols - 1) slow
            rx = ((n_fast_cols - 1) * self.r_fast + 0.5 * (self.r_fast + self.r_slow) + (n_slow_cols - 1) * self.r_slow) / float(width - 1)
            return rx, ry
        if width <= 1:
            return float(self.bond_r_x(np.int64(y0), np.int64(x0))), float(self.bond_r_y(np.int64(y0), np.int64(x0)))
        ys = np.arange(y0, y0 + width, dtype=np.int64)
        xs = np.arange(x0, x0 + width, dtype=np.int64)
        rx = float(np.mean(self.bond_r_x(ys[:, None], xs[None, :-1])))
        ry = float(np.mean(self.bond_r_y(ys[:-1, None], xs[None, :])))
        return rx, ry

    def face_mean_r(self, is_y: bool, y0: int, x0: int, width: int) -> float:
        if self.is_uniform:
            return self.r_fast
        if self.kind == "slab":
            ix = self.interface_x
            if not is_y:
                # Vertical face at fine column x0 connecting x0 to (x0 + 1) % L
                xr = (x0 + 1) % self.side_l
                r0 = self.r_fast if x0 < ix else self.r_slow
                r1 = self.r_fast if xr < ix else self.r_slow
                return 0.5 * (r0 + r1)
            # Horizontal face along x in [x0, x0 + width)
            if x0 + width <= ix:
                return self.r_fast
            if x0 >= ix:
                return self.r_slow
            n_fast = ix - x0
            return (n_fast * self.r_fast + (width - n_fast) * self.r_slow) / float(width)
        if not is_y:
            ys = np.arange(y0, y0 + width, dtype=np.int64)
            return float(np.mean(self.bond_r_x(ys, np.int64(x0))))
        xs = np.arange(x0, x0 + width, dtype=np.int64)
        return float(np.mean(self.bond_r_y(np.int64(y0), xs)))

    def patch_4x4_bond_r(
        self, y0: int, x0: int, child_width: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (rx_in(4,3), ry_in(3,4), rx_l(4), rx_r(4), ry_u(4), ry_d(4)) for a 4x4 split."""
        if self.is_uniform:
            return (
                np.full((4, 3), self.r_fast),
                np.full((3, 4), self.r_fast),
                np.full(4, self.r_fast),
                np.full(4, self.r_fast),
                np.full(4, self.r_fast),
                np.full(4, self.r_fast),
            )
        cw = child_width
        L = self.side_l
        rx_in = np.empty((4, 3), dtype=np.float64)
        ry_in = np.empty((3, 4), dtype=np.float64)
        rx_l = np.empty(4, dtype=np.float64)
        rx_r = np.empty(4, dtype=np.float64)
        ry_u = np.empty(4, dtype=np.float64)
        ry_d = np.empty(4, dtype=np.float64)
        for iy in range(4):
            yy = (y0 + iy * cw) % L
            rx_l[iy] = self.face_mean_r(False, yy, (x0 - 1) % L, cw)
            rx_r[iy] = self.face_mean_r(False, yy, (x0 + 4 * cw - 1) % L, cw)
            for ix in range(3):
                rx_in[iy, ix] = self.face_mean_r(False, yy, (x0 + (ix + 1) * cw - 1) % L, cw)
        for ix in range(4):
            xx = (x0 + ix * cw) % L
            ry_u[ix] = self.face_mean_r(True, (y0 - 1) % L, xx, cw)
            ry_d[ix] = self.face_mean_r(True, (y0 + 4 * cw - 1) % L, xx, cw)
            for iy in range(3):
                ry_in[iy, ix] = self.face_mean_r(True, (y0 + (iy + 1) * cw - 1) % L, xx, cw)
        return rx_in, ry_in, rx_l, rx_r, ry_u, ry_d

    def fine_bond_r_fields(self) -> Tuple[np.ndarray, np.ndarray]:
        """Dense (L, L) bond r_eff arrays used ONLY by fine_gt and terminal evaluation."""
        L = self.side_l
        if self.is_uniform:
            r = np.full((L, L), self.r_fast, dtype=np.float64)
            return r, r.copy()
        yy, xx = np.indices((L, L), dtype=np.int64)
        return self.bond_r_x(yy, xx), self.bond_r_y(yy, xx)


def medium_from_world(world: Dict[str, Any]) -> LivingMedium:
    L = int(world["side_l"])
    gate = str(world["gate"])
    if gate == "gate2_recursive_3lvl":
        r_e = float(world["r_eff"])
        return LivingMedium(L, "uniform", r_e, r_e)
    if gate == "gate3_heterogeneous_media":
        sub = str(world["subtype"])
        if sub == "oblique_slab":
            return LivingMedium(L, "slab", float(world["r_fast"]), float(world["r_slow"]), interface_x=int(world["interface_x"]))
        return LivingMedium(
            L,
            "lens",
            float(world["r_fast"]),
            float(world["r_slow"]),
            lens_cx=float(world["lens_cx"]),
            lens_cy=float(world["lens_cy"]),
            lens_r=float(world["lens_r"]),
        )
    # Gate 4
    if str(world.get("subtype", "")) == "het_slab_256":
        return LivingMedium(L, "slab", float(world["r_fast"]), float(world["r_slow"]), interface_x=int(world["interface_x"]))
    r_e = float(world["r_fast"])
    return LivingMedium(L, "uniform", r_e, r_e)


# ---------------------------------------------------------------------------
# 3. Gate 1 — Formal 10-Law Spot Panel & Autonomous Multi-Level Tree ODE
# ---------------------------------------------------------------------------


def run_gate1_spot_panel() -> Dict[str, Any]:
    """Machine-precision witnesses of all 10 Lean theorems in RecursiveMultilevelHandoff.lean."""
    rng = rng_stream(5100999, DOMAIN_SIM_INIT)

    # Law 1: Multi-level series conductance ramp-flux invariance & heterogeneous flux continuity
    j_u = 4.83
    max_ramp_err = 0.0
    for sp, sq in ((1.0, 1.0), (1.0, 4.0), (4.0, 4.0), (4.0, 16.0), (16.0, 16.0)):
        g_u = float(multilevel_conductance(sp, sq, j_u, j_u, j_u))
        max_ramp_err = max(max_ramp_err, abs(g_u * 0.5 * (sp + sq) - j_u))
    ja, js, jb = 8.40, 4.10, 1.75
    ra = (4.0 - 1.0) / (2.0 * ja) + 1.0 / (2.0 * js)
    rb = 1.0 / (2.0 * js) + (16.0 - 1.0) / (2.0 * jb)
    th_p, th_q = 0.15, 0.95
    th_m = (rb * th_p + ra * th_q) / (ra + rb)
    g_het = float(multilevel_conductance(4.0, 16.0, ja, js, jb))
    law1_het_flux_err = max(abs((th_m - th_p) / ra - (th_q - th_m) / rb), abs((th_m - th_p) / ra - g_het * (th_q - th_p)))

    # Law 2: Multi-level tree Newton's 3rd law momentum conservation
    n_c = 18
    masses = np.array([1.0] * 8 + [16.0] * 6 + [256.0] * 4, dtype=np.float64)
    th_c = rng.uniform(-1.0, 1.0, n_c)
    eu = rng.integers(0, n_c, 35)
    ev = (eu + rng.integers(1, n_c, 35)) % n_c
    wg = rng.uniform(0.5, 12.0, 35)
    fe = wg * np.sin(th_c[ev] - th_c[eu])
    f_net = np.bincount(eu, weights=fe, minlength=n_c) - np.bincount(ev, weights=fe, minlength=n_c)
    law2_tree_mom_err = abs(float(np.sum(f_net)))

    # Law 3: Recursive 2-stage L2 -> L1 -> L0 momentum & compounding kinetic-injection Pythagorean ladder
    b1, b0, m0 = 16, 16, 1.0
    m1, m2 = b0 * m0, b1 * b0 * m0
    v2 = 0.35
    dv1 = rng.normal(0.0, 0.18, b1)
    dv1 -= np.mean(dv1)
    v1 = v2 + dv1
    v0 = np.empty((b1, b0), dtype=np.float64)
    for c in range(b1):
        dv0 = rng.normal(0.0, 0.09, b0)
        dv0 -= np.mean(dv0)
        v0[c] = v1[c] + dv0
    t2 = 0.5 * m2 * v2 * v2
    t1 = 0.5 * m1 * float(np.sum(v1 * v1))
    t0 = 0.5 * m0 * float(np.sum(v0 * v0))
    dt21 = 0.5 * m1 * float(np.sum((v1 - v2) ** 2))
    dt10 = 0.5 * m0 * float(np.sum((v0 - v1[:, None]) ** 2))
    law3_rec_mom_err = max(
        abs(float(np.sum(m0 * v0)) - m2 * v2),
        abs(float(np.sum(m1 * v1)) - m2 * v2),
    )
    law3_pyth_err = max(abs(t1 - (t2 + dt21)), abs(t0 - (t2 + dt21 + dt10)))
    law3_compound_ok = bool((t2 < t1) and (t1 < t0) and (dt21 > 0.0) and (dt10 > 0.0))

    # Law 4 & Law 5: 1D exact piecewise-linear heterogeneous recovery + 2D weighted 4x4 interface KKT
    m_seg, n_seg = 2, 2  # b = 3 interior sites, 4 bonds (2 fast J_A, 2 slow J_B)
    u_l, u_r = -0.35, 0.65
    delta = u_r - u_l
    j_1d = np.array([ja, ja, jb, jb], dtype=np.float64)
    phi_flux = delta / (m_seg / ja + n_seg / jb)
    u_star_1d = np.array([u_l + phi_flux / ja, u_l + 2.0 * phi_flux / ja, u_l + 2.0 * phi_flux / ja + phi_flux / jb])
    u_unif_1d = np.array([u_l + k * (delta / 4.0) for k in (1, 2, 3)], dtype=np.float64)

    def _e1d(u_arr: np.ndarray) -> float:
        ext = np.concatenate([[u_l], u_arr, [u_r]])
        return 0.5 * float(np.sum(j_1d * np.diff(ext) ** 2))

    e_star_1d = _e1d(u_star_1d)
    e_unif_1d = _e1d(u_unif_1d)
    e_gap_formula = (m_seg * n_seg * (ja - jb) ** 2) / (2.0 * (m_seg + n_seg) ** 2 * (m_seg * jb + n_seg * ja)) * delta * delta
    law5_unif_gap_err = abs((e_unif_1d - e_star_1d) - e_gap_formula)
    # 2D 4x4 straddling-interface witness (left half fast J_A, right half slow J_B)
    jx_in = np.array([[ja, 0.5 * (ja + jb), jb]] * 4, dtype=np.float64)
    jy_in = np.array([[ja, ja, jb, jb]] * 3, dtype=np.float64)
    jx_l, jx_r = np.full(4, ja), np.full(4, jb)
    jy_u, jy_d = np.array([ja, ja, jb, jb]), np.array([ja, ja, jb, jb])
    # Exact 2D constant-flux x-refracted profile + gentle y slope
    jm = 0.5 * (ja + jb)
    r_tot = 1.0 / ja + 1.0 / ja + 1.0 / jm + 1.0 / jb + 1.0 / jb
    fx_2d = 0.80 / r_tot
    x_prof = np.array([0.0, fx_2d / ja, fx_2d * (2.0 / ja), fx_2d * (2.0 / ja + 1.0 / jm), fx_2d * (2.0 / ja + 1.0 / jm + 1.0 / jb), 0.80])
    center_2d = float(np.mean(x_prof[1:5]))
    bl_2d = np.full(4, x_prof[0])
    br_2d = np.full(4, x_prof[5])
    bu_2d = x_prof[1:5].copy()
    bd_2d = x_prof[1:5].copy()
    p_w = weighted_kirchhoff_lift_4x4(center_2d, bl_2d, br_2d, bu_2d, bd_2d, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, False, True)
    p_u = weighted_kirchhoff_lift_4x4(center_2d, bl_2d, br_2d, bu_2d, bd_2d, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, False, False)
    p_r = np.full((4, 4), center_2d, dtype=np.float64)
    law4_kkt_err = weighted_kkt_residual_4x4(center_2d, p_w, bl_2d, br_2d, bu_2d, bd_2d, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, False)
    law5_rec_err = float(np.max(np.abs(p_w - x_prof[1:5][None, :])))
    ew_2d = weighted_xy_energy_4x4(p_w, bl_2d, br_2d, bu_2d, bd_2d, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d)
    eu_2d = weighted_xy_energy_4x4(p_u, bl_2d, br_2d, bu_2d, bd_2d, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d)
    er_2d = weighted_xy_energy_4x4(p_r, bl_2d, br_2d, bu_2d, bd_2d, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d)
    law5_2d_ordered = bool((ew_2d < eu_2d) and (eu_2d < er_2d))

    # Law 6: Heterogeneous living wave speed, Snell bending, and exact Fresnel flux conservation
    k_a = find_u1_clr_equilibrium(22.0, 1.0)
    k_b = find_u1_clr_equilibrium(7.5, 1.0)
    j_a, j_b = float(log_i0(k_a)), float(log_i0(k_b))
    c_a, c_b = math.sqrt(j_a), math.sqrt(j_b)
    n_ba = c_a / c_b
    r_fres = (c_a - c_b) / (c_a + c_b)
    t_fres = 2.0 * c_a / (c_a + c_b)
    law6_fresnel_err = abs(r_fres * r_fres + (c_b / c_a) * t_fres * t_fres - 1.0)

    # Law 7: Heterogeneous multi-level living free-capital Lyapunov balance (4th-order central stencil)
    r_e_arr = np.where(np.arange(35) % 2 == 0, 22.0, 7.5)
    k_e0 = np.where(r_e_arr > 15.0, k_a, k_b) + rng.uniform(-0.2, 0.2, 35)
    v_c0 = rng.normal(0.0, 0.4, n_c)
    gam_s, eta_s = 0.25, 0.30

    def _l_func(th_x: np.ndarray, v_x: np.ndarray, k_x: np.ndarray) -> float:
        f_cap = float(np.sum(wg * (log_i0(k_x) * np.cos(th_x[ev] - th_x[eu]) - (k_x * k_x) / r_e_arr)))
        t_kin = 0.5 * float(np.sum(masses * v_x * v_x))
        return f_cap - t_kin

    def _rhs_ode(th_x: np.ndarray, v_x: np.ndarray, k_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        je, r1e = log_i0_and_r1(k_x)
        f_ed = wg * je * np.sin(th_x[ev] - th_x[eu])
        fc = np.bincount(eu, weights=f_ed, minlength=n_c) - np.bincount(ev, weights=f_ed, minlength=n_c)
        dv = (fc - gam_s * masses * v_x) / masses
        dk = eta_s * (r1e * np.cos(th_x[ev] - th_x[eu]) - 2.0 * k_x / r_e_arr)
        return v_x, dv, dk

    dth0, dv0, dk0 = _rhs_ode(th_c, v_c0, k_e0)
    g_clr0 = bessel_r1(k_e0) * np.cos(th_c[ev] - th_c[eu]) - 2.0 * k_e0 / r_e_arr
    diss_analytic = gam_s * float(np.sum(masses * v_c0 * v_c0)) + eta_s * float(np.sum(wg * g_clr0 * g_clr0))
    eps = 1e-4

    def _rk4_step(dt_s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        k1 = _rhs_ode(th_c, v_c0, k_e0)
        k2 = _rhs_ode(th_c + 0.5 * dt_s * k1[0], v_c0 + 0.5 * dt_s * k1[1], k_e0 + 0.5 * dt_s * k1[2])
        k3 = _rhs_ode(th_c + 0.5 * dt_s * k2[0], v_c0 + 0.5 * dt_s * k2[1], k_e0 + 0.5 * dt_s * k2[2])
        k4 = _rhs_ode(th_c + dt_s * k3[0], v_c0 + dt_s * k3[1], k_e0 + dt_s * k3[2])
        return (
            th_c + (dt_s / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            v_c0 + (dt_s / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
            k_e0 + (dt_s / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
        )

    lm2 = _l_func(*_rk4_step(-2.0 * eps))
    lm1 = _l_func(*_rk4_step(-eps))
    lp1 = _l_func(*_rk4_step(eps))
    lp2 = _l_func(*_rk4_step(2.0 * eps))
    dl_num = (-lp2 + 8.0 * lp1 - 8.0 * lm1 + lm2) / (12.0 * eps)
    law7_het_lyap_err = abs(dl_num - diss_analytic)

    # Law 8: 3-level tree mass conservation & L1->L2 super-block compression
    n0_s, n1_s, n2_s, L_s = 1280, 112, 52, 128
    area_ok = (n0_s + 16 * n1_s + 256 * n2_s == L_s * L_s)
    dof_3 = (n0_s + n1_s + n2_s) / float(L_s * L_s)
    dof_2 = (n0_s + n1_s + 16 * n2_s) / float(L_s * L_s)
    law8_ok = bool(area_ok and (1.0 / 256.0 <= dof_3 < dof_2 <= 1.0))

    # Law 9: Heterogeneous living interface bond bruising vs frozen zero drift
    da, db = 0.25, 0.55
    drift_a = float(clr_drift_u1(k_a, math.cos(da), 22.0, eta_s))
    drift_b = float(clr_drift_u1(k_b, math.cos(db), 7.5, eta_s))
    ub_a = -(2.0 * eta_s / (math.pi * math.pi)) * da * da * float(bessel_r1(k_a))
    ub_b = -(2.0 * eta_s / (math.pi * math.pi)) * db * db * float(bessel_r1(k_b))
    law9_ok = bool(
        (drift_a <= ub_a + 1e-15)
        and (drift_a < 0.0)
        and (drift_b <= ub_b + 1e-15)
        and (drift_b < 0.0)
        and (float(clr_drift_u1(k_a, math.cos(da), 22.0, 0.0)) == 0.0)
    )

    # Law 10: Exact match to Foundation Module 92 kirchhoffSeriesConductance
    k_in_m, k_bar_m, b_m = 6.2, 4.1, 4.0
    g_ms3 = float(multilevel_conductance(b_m, b_m, k_in_m, k_bar_m, k_in_m))
    g_mod92 = 1.0 / ((b_m - 1.0) / k_in_m + 1.0 / k_bar_m)
    law10_mod92_err = abs(g_ms3 - g_mod92)

    return {
        "world_id": "g1_spot_panel",
        "gate": "gate1_spot",
        "law1_ramp_flux_err": float(max_ramp_err),
        "law1_het_flux_err": float(law1_het_flux_err),
        "law2_tree_mom_err": float(law2_tree_mom_err),
        "law3_rec_mom_err": float(law3_rec_mom_err),
        "law3_pyth_err": float(law3_pyth_err),
        "law3_compound_ok": law3_compound_ok,
        "law4_kkt_err": float(law4_kkt_err),
        "law5_rec_err": float(law5_rec_err),
        "law5_unif_gap_err": float(law5_unif_gap_err),
        "law5_2d_e_weighted": float(ew_2d),
        "law5_2d_e_unweighted": float(eu_2d),
        "law5_2d_e_rigid": float(er_2d),
        "law5_2d_ordered": law5_2d_ordered,
        "law6_n_ba": float(n_ba),
        "law6_fresnel_err": float(law6_fresnel_err),
        "law7_het_lyap_err": float(law7_het_lyap_err),
        "law8_tree_mass_dof_ok": law8_ok,
        "law9_het_bruising_ok": law9_ok,
        "law9_drift_fast": float(drift_a),
        "law9_drift_slow": float(drift_b),
        "law10_mod92_err": float(law10_mod92_err),
    }


def _integrate_tree_ode(
    th0: np.ndarray,
    v0: np.ndarray,
    k0: np.ndarray,
    masses: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    wg: np.ndarray,
    r_e: np.ndarray,
    gamma: float,
    eta_k: float,
    dt: float,
    n_steps: int,
) -> Dict[str, Any]:
    """2nd-order exponential Velocity-Verlet Strang + midpoint RK2 CLR on a heterogeneous multi-level tree."""
    n_c = th0.size
    th = th0.copy()
    v = v0.copy()
    k = k0.copy()
    inv_m = 1.0 / masses
    c1 = math.exp(-0.5 * gamma * dt)
    c2 = 0.5 * dt if gamma == 0.0 else (1.0 - c1) / gamma

    def _force(th_x: np.ndarray, k_x: np.ndarray) -> np.ndarray:
        fe = wg * log_i0(k_x) * np.sin(th_x[ev] - th_x[eu])
        return np.bincount(eu, weights=fe, minlength=n_c) - np.bincount(ev, weights=fe, minlength=n_c)

    def _eval_FL(th_x: np.ndarray, v_x: np.ndarray, k_x: np.ndarray) -> Tuple[float, float]:
        f_cap = float(np.sum(wg * (log_i0(k_x) * np.cos(th_x[ev] - th_x[eu]) - (k_x * k_x) / r_e)))
        t_kin = 0.5 * float(np.sum(masses * v_x * v_x))
        return f_cap, f_cap - t_kin

    def _diss(th_x: np.ndarray, v_x: np.ndarray, k_x: np.ndarray) -> float:
        g = bessel_r1(k_x) * np.cos(th_x[ev] - th_x[eu]) - 2.0 * k_x / r_e
        return gamma * float(np.sum(masses * v_x * v_x)) + eta_k * float(np.sum(wg * g * g))

    p0 = float(np.sum(masses * v))
    f_prev, l_prev = _eval_FL(th, v, k)
    l0 = l_prev
    d_prev = _diss(th, v, k)
    f_cur = _force(th, k)

    max_mom_drift = 0.0
    max_ham_drift = 0.0
    min_dL = float("inf")
    max_bal_err = 0.0
    min_k = float(np.min(k))
    f_pos = 0
    f_neg = 0

    for _ in range(n_steps):
        vh = c1 * v + c2 * (f_cur * inv_m)
        th_new = th + dt * vh
        if eta_k > 0.0:
            th_mid = 0.5 * (th + th_new)
            cm = np.cos(th_mid[ev] - th_mid[eu])
            dk1 = eta_k * (cm * bessel_r1(k) - 2.0 * k / r_e)
            k_mid = k + 0.5 * dt * dk1
            dk2 = eta_k * (cm * bessel_r1(k_mid) - 2.0 * k_mid / r_e)
            k_new = k + dt * dk2
        else:
            k_new = k
        f_new = _force(th_new, k_new)
        v_new = c1 * vh + c2 * (f_new * inv_m)

        f_now, l_now = _eval_FL(th_new, v_new, k_new)
        d_now = _diss(th_new, v_new, k_new)
        dl = l_now - l_prev
        df = f_now - f_prev
        if df > 1e-12:
            f_pos += 1
        elif df < -1e-12:
            f_neg += 1
        min_dL = min(min_dL, dl)
        max_bal_err = max(max_bal_err, abs(dl - 0.5 * dt * (d_prev + d_now)))
        max_mom_drift = max(max_mom_drift, abs(float(np.sum(masses * v_new)) - p0))
        max_ham_drift = max(max_ham_drift, abs(l_now - l0))
        min_k = min(min_k, float(np.min(k_new)))

        th, v, k, f_cur = th_new, v_new, k_new, f_new
        f_prev, l_prev, d_prev = f_now, l_now, d_now

    return {
        "th": th,
        "v": v,
        "k": k,
        "max_mom_drift": float(max_mom_drift),
        "max_ham_drift": float(max_ham_drift),
        "min_dL": float(min_dL),
        "dL_total": float(l_prev - l0),
        "max_bal_err": float(max_bal_err),
        "min_k": float(min_k),
        "f_pos_steps": int(f_pos),
        "f_neg_steps": int(f_neg),
    }


def run_gate1_ode_world(world: Dict[str, Any]) -> Dict[str, Any]:
    """Autonomous multi-level heterogeneous living tree ODE verification (symplectic + living Lyapunov)."""
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)
    n_c = int(world["n_cells"])
    r_fast = float(world["r_fast"])
    r_slow = float(world["r_slow"])
    gamma = float(world["gamma"])
    eta_k = float(world["eta_k"])
    dt = float(world["dt"])
    n_steps = int(world["n_steps"])

    # Assign 3-level heterogeneous masses (L0: 1, L1: 16, L2: 256)
    lvls = np.arange(n_c) % 3
    masses = CELL_MASS_MULT_BY_LVL[lvls].copy()
    # Build connected sparse multi-level graph (ring + chords across levels)
    eu_list, ev_list, wg_list, re_list = [], [], [], []
    for i in range(n_c):
        for step_j in (1, 3, 7):
            j = (i + step_j) % n_c
            if i < j:
                eu_list.append(i)
                ev_list.append(j)
                wg_list.append(float(min(CELL_WIDTH_BY_LVL[lvls[i]], CELL_WIDTH_BY_LVL[lvls[j]])))
                # Alternating edge-index assignment ensures exact ~50/50 fast & slow bonds across all even n_c
                re_list.append(r_fast if ((len(eu_list) - 1) % 2 == 0) else r_slow)
    eu = np.array(eu_list, dtype=np.int32)
    ev = np.array(ev_list, dtype=np.int32)
    wg = np.array(wg_list, dtype=np.float64)
    r_e = np.array(re_list, dtype=np.float64)

    th0 = rng.uniform(-0.85, 0.85, n_c)
    v0 = rng.normal(0.0, 1.80, n_c) / np.sqrt(masses)
    k0 = np.array([find_u1_clr_equilibrium(float(rv), 1.0) for rv in r_e], dtype=np.float64) + rng.uniform(-0.25, 0.25, r_e.size)

    # 1. Undamped frozen symplectic Hamiltonian limit (gamma = 0, eta_k = 0)
    s1 = _integrate_tree_ode(th0, v0, k0, masses, eu, ev, wg, r_e, 0.0, 0.0, dt, n_steps)
    s2 = _integrate_tree_ode(th0, v0, k0, masses, eu, ev, wg, r_e, 0.0, 0.0, 0.5 * dt, 2 * n_steps)
    s4 = _integrate_tree_ode(th0, v0, k0, masses, eu, ev, wg, r_e, 0.0, 0.0, 0.25 * dt, 4 * n_steps)
    err_s12 = float(np.sqrt(np.mean((s1["th"] - s2["th"]) ** 2 + (s1["v"] - s2["v"]) ** 2)))
    err_s24 = float(np.sqrt(np.mean((s2["th"] - s4["th"]) ** 2 + (s2["v"] - s4["v"]) ** 2)))
    symp_ref = err_s24 / max(err_s12, 1e-16)

    # 2. Living damped multi-level tree (gamma > 0, eta_k > 0)
    l1 = _integrate_tree_ode(th0, v0, k0, masses, eu, ev, wg, r_e, gamma, eta_k, dt, n_steps)
    l2 = _integrate_tree_ode(th0, v0, k0, masses, eu, ev, wg, r_e, gamma, eta_k, 0.5 * dt, 2 * n_steps)
    l4 = _integrate_tree_ode(th0, v0, k0, masses, eu, ev, wg, r_e, gamma, eta_k, 0.25 * dt, 4 * n_steps)
    err_l12 = float(np.sqrt(np.mean((l1["th"] - l2["th"]) ** 2 + (l1["v"] - l2["v"]) ** 2) + np.mean((l1["k"] - l2["k"]) ** 2)))
    err_l24 = float(np.sqrt(np.mean((l2["th"] - l4["th"]) ** 2 + (l2["v"] - l4["v"]) ** 2) + np.mean((l2["k"] - l4["k"]) ** 2)))
    liv_ref = err_l24 / max(err_l12, 1e-16)

    # Exact deterministic replay from initial state
    l1_rep = _integrate_tree_ode(th0, v0, k0, masses, eu, ev, wg, r_e, gamma, eta_k, dt, n_steps)
    restore_diff = max(
        float(np.max(np.abs(l1["th"] - l1_rep["th"]))),
        float(np.max(np.abs(l1["v"] - l1_rep["v"]))),
        float(np.max(np.abs(l1["k"] - l1_rep["k"]))),
    )

    n_fast_edges = int(np.sum(np.abs(r_e - r_fast) <= 1e-12))
    n_slow_edges = int(np.sum(np.abs(r_e - r_slow) <= 1e-12))
    return {
        "world_id": world["world_id"],
        "gate": "gate1_ode",
        "seed": int(world["seed"]),
        "n_cells": n_c,
        "n_fast_edges": n_fast_edges,
        "n_slow_edges": n_slow_edges,
        "work_auto": 0.0,
        "symp_max_mom_drift": s1["max_mom_drift"],
        "symp_max_ham_drift": s1["max_ham_drift"],
        "symp_refine_ratio": float(symp_ref),
        "liv_min_dL": l1["min_dL"],
        "liv_dL_total": l1["dL_total"],
        "liv_bal_prod": l1["max_bal_err"],
        "liv_bal_quarter": l4["max_bal_err"],
        "liv_min_k": l1["min_k"],
        "liv_f_pos_steps": l1["f_pos_steps"],
        "liv_f_neg_steps": l1["f_neg_steps"],
        "liv_refine_ratio": float(liv_ref),
        "restore_diff": float(restore_diff),
    }


# ---------------------------------------------------------------------------
# 4. Unidirectional 2D Wave Packet Initializer & Gold-Standard Vectorized Fine GT
# ---------------------------------------------------------------------------


def init_wave_packet_unidirectional(
    side_l: int,
    x0: float,
    y0: float,
    amp: float,
    sigma_x: float,
    sigma_y: float,
    kx0: float,
    ky0: float,
    j_ref: float,
    mass: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unidirectional +x propagating 2D Goldstone wave packet via exact discrete dispersion branch."""
    yy, xx = np.indices((side_l, side_l), dtype=np.float64)
    dx = (xx - x0 + 0.5 * side_l) % side_l - 0.5 * side_l
    dy = (yy - y0 + 0.5 * side_l) % side_l - 0.5 * side_l
    env = np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))
    th0 = amp * env * np.cos(kx0 * dx + ky0 * dy)
    th0 -= float(np.mean(th0))

    qx = 2.0 * math.pi * np.fft.fftfreq(side_l)[None, :]
    qy = 2.0 * math.pi * np.fft.fftfreq(side_l)[:, None]
    omega = np.sqrt(np.maximum((j_ref / mass) * (4.0 * np.sin(0.5 * qx) ** 2 + 4.0 * np.sin(0.5 * qy) ** 2), 0.0))
    # Select +x propagating branch (stationary qx=0 and Nyquist qx=pi carry zero branch sign)
    sgn_x = np.where(np.sin(qx) > 1e-12, 1.0, np.where(np.sin(qx) < -1e-12, -1.0, 0.0))
    th_hat = np.fft.fft2(th0)
    v_hat = (-1j * omega * sgn_x) * th_hat
    v0 = np.real(np.fft.ifft2(v_hat)).astype(np.float64)
    return th0.astype(np.float64), v0


def init_living_bonds_fine(
    rng: np.random.Generator,
    th0: np.ndarray,
    medium: LivingMedium,
    k_pert: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Initialize strictly positive heterogeneous living bonds near local CliffordCLR equilibrium."""
    rx, ry = medium.fine_bond_r_fields()
    k_eq_x = medium.k_eq_approx_array(rx)
    k_eq_y = medium.k_eq_approx_array(ry)
    # Slight smooth alignment depression + tiny reproducible deterministic heterogeneity
    cx = np.cos(np.roll(th0, -1, axis=1) - th0)
    cy = np.cos(np.roll(th0, -1, axis=0) - th0)
    kx0 = np.maximum(k_eq_x * (0.96 + 0.04 * cx) + rng.uniform(-k_pert, k_pert, th0.shape), 0.5)
    ky0 = np.maximum(k_eq_y * (0.96 + 0.04 * cy) + rng.uniform(-k_pert, k_pert, th0.shape), 0.5)
    return kx0.astype(np.float64), ky0.astype(np.float64)


def run_fine_gt_2d(
    th0: np.ndarray,
    v0: np.ndarray,
    kx0: np.ndarray,
    ky0: np.ndarray,
    medium: LivingMedium,
    mass: float,
    gamma: float,
    eta_k: float,
    dt: float,
    n_steps: int,
    split_interval: int = 4,
    record_snapshots: bool = False,
) -> Dict[str, Any]:
    """Gold-standard direct contiguous 2D vectorized fine ground-truth living solver (zero sparse overhead)."""
    L = int(th0.shape[0])
    th = th0.copy()
    v = v0.copy()
    kx = kx0.copy()
    ky = ky0.copy()
    if medium.is_uniform:
        two_over_rx: Any = 2.0 / medium.r_fast
        two_over_ry: Any = 2.0 / medium.r_fast
    else:
        rx, ry = medium.fine_bond_r_fields()
        two_over_rx = 2.0 / rx
        two_over_ry = 2.0 / ry
        del rx, ry
    inv_m = 1.0 / mass
    c1 = math.exp(-0.5 * gamma * dt)
    c2 = 0.5 * dt if gamma == 0.0 else (1.0 - c1) / gamma
    total_force_bond_evals = 0

    def _force(t_a: np.ndarray, kx_a: np.ndarray, ky_a: np.ndarray) -> np.ndarray:
        nonlocal total_force_bond_evals
        total_force_bond_evals += 2 * L * L
        fx = log_i0(kx_a) * np.sin(np.roll(t_a, -1, axis=1) - t_a)
        fy = log_i0(ky_a) * np.sin(np.roll(t_a, -1, axis=0) - t_a)
        return (fx - np.roll(fx, 1, axis=1) + fy - np.roll(fy, 1, axis=0)) * inv_m

    f_cur = _force(th, kx, ky)
    snaps: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    # Symmetric persistent runtime NumPy array footprint across stepping loop:
    # th, v, kx, ky, f_cur (+ two_over_rx, two_over_ry when heterogeneous)
    state_bytes = int(th.nbytes + v.nbytes + kx.nbytes + ky.nbytes + f_cur.nbytes)
    if not medium.is_uniform:
        state_bytes += int(two_over_rx.nbytes + two_over_ry.nbytes)

    def _step_fine_once() -> None:
        nonlocal th, v, kx, ky, f_cur
        vh = c1 * v + c2 * f_cur
        th_new = th + dt * vh
        if eta_k > 0.0:
            th_mid = 0.5 * (th + th_new)
            cx_m = np.cos(np.roll(th_mid, -1, axis=1) - th_mid)
            cy_m = np.cos(np.roll(th_mid, -1, axis=0) - th_mid)
            kx_mid = kx + 0.5 * dt * eta_k * (cx_m * bessel_r1(kx) - two_over_rx * kx)
            ky_mid = ky + 0.5 * dt * eta_k * (cy_m * bessel_r1(ky) - two_over_ry * ky)
            kx = kx + dt * eta_k * (cx_m * bessel_r1(kx_mid) - two_over_rx * kx_mid)
            ky = ky + dt * eta_k * (cy_m * bessel_r1(ky_mid) - two_over_ry * ky_mid)
        f_new = _force(th_new, kx, ky)
        v = c1 * vh + c2 * f_new
        th, f_cur = th_new, f_new

    del th0, v0, kx0, ky0
    for step in range(n_steps):
        _step_fine_once()
        if record_snapshots and ((step + 1) % split_interval == 0):
            snaps[step] = (th.copy(), v.copy())

    return {
        "th": th,
        "v": v,
        "kx": kx,
        "ky": ky,
        "snapshots": snaps,
        "state_bytes": state_bytes,
        "bond_evals": int(total_force_bond_evals),
    }


# ---------------------------------------------------------------------------
# 5. TRUE Sparse 3-Level 2:1-Graded Living Adaptive Wave Engine (L0:1x1, L1:4x4, L2:16x16)
# ---------------------------------------------------------------------------


def _enforce_2to1_balance(state_l2: np.ndarray, state_l1: np.ndarray) -> None:
    """Enforce exact 2:1 graded balance: any L2 super-block 4-adjacent to an L0-refined L1 block
    is promoted to L1 (state_l2=1, 16 children state_l1=1). Modifies in-place."""
    n2 = state_l2.shape[0]
    n1 = state_l1.shape[0]
    ref_l1 = (state_l1 == 2)
    if not np.any(ref_l1):
        return
    # Check 4-neighborhood of refined L1 blocks and find which L2 super-blocks contain any neighbor
    nbr_l1 = (
        ref_l1
        | np.roll(ref_l1, 1, axis=0)
        | np.roll(ref_l1, -1, axis=0)
        | np.roll(ref_l1, 1, axis=1)
        | np.roll(ref_l1, -1, axis=1)
    )
    need_l2 = np.any(nbr_l1.reshape(n2, 4, n2, 4), axis=(1, 3))
    promote = need_l2 & (state_l2 == 0)
    if np.any(promote):
        state_l2[promote] = 1
        s1_4 = state_l1.reshape(n2, 4, n2, 4)
        s1_4[promote[:, None, :, None] & np.ones((1, 4, 1, 4), dtype=bool)] = 1


def verify_tree_invariants(state_l2: np.ndarray, state_l1: np.ndarray, side_l: int) -> Tuple[bool, int, int, int]:
    """Verify exact 3-level area/mass coverage AND exact 2:1 graded tree balance."""
    n2 = side_l // 16
    n1 = side_l // 4
    s1_4 = state_l1.reshape(n2, 4, n2, 4)
    # Consistency between state_l2 and state_l1
    if np.any((state_l2 == 0)[:, None, :, None] & (s1_4 != 0)):
        return False, 0, 0, 0
    if np.any((state_l2 == 1)[:, None, :, None] & (s1_4 == 0)):
        return False, 0, 0, 0
    cnt_l2 = int(np.sum(state_l2 == 0))
    cnt_l1 = int(np.sum(state_l1 == 1))
    cnt_l0 = int(np.sum(state_l1 == 2)) * 16
    if cnt_l0 + 16 * cnt_l1 + 256 * cnt_l2 != side_l * side_l:
        return False, cnt_l0, cnt_l1, cnt_l2
    # Check 2:1 balance: no L0-refined L1 block 4-adjacent to an L2 leaf
    ref_l1 = (state_l1 == 2)
    l2_leaf_on_l1 = np.repeat(np.repeat(state_l2 == 0, 4, axis=0), 4, axis=1)
    for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
        if np.any(ref_l1 & np.roll(l2_leaf_on_l1, shift, axis=axis)):
            return False, cnt_l0, cnt_l1, cnt_l2
    return True, cnt_l0, cnt_l1, cnt_l2


def _initialize_sparse_3level_state(
    th0: np.ndarray,
    v0: np.ndarray,
    kx0: np.ndarray,
    ky0: np.ndarray,
    medium: LivingMedium,
    mode: str,
    max_level: int,
    forced_tree_trace: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]],
    l0_split_disp: float,
    l0_split_ang: float,
    l0_split_vstd: float,
    l1_split_ang: float,
    l1_merge_disp: float,
    l1_merge_vstd: float,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    Dict[Tuple[int, int], List[float]],
    Dict[Tuple[int, int], List[float]],
    Dict[Tuple[int, int], List[Any]],
]:
    """Isolated initialization helper so all temporary partition arrays are freed immediately before stepping."""
    L = int(th0.shape[0])
    n2, n1 = L // 16, L // 4
    if forced_tree_trace is not None and (-1 in forced_tree_trace):
        state_l2 = forced_tree_trace[-1][0].copy()
        state_l1 = forced_tree_trace[-1][1].copy()
    elif mode == "uniform_l2":
        state_l2 = np.zeros((n2, n2), dtype=np.uint8)
        state_l1 = np.zeros((n1, n1), dtype=np.uint8)
    else:
        th4 = th0.reshape(n1, 4, n1, 4)
        v4 = v0.reshape(n1, 4, n1, 4)
        disp0 = 1.0 - np.hypot(np.mean(np.cos(th4), axis=(1, 3)), np.mean(np.sin(th4), axis=(1, 3)))
        vstd0 = np.std(v4, axis=(1, 3))
        ix0 = np.max(np.abs(wrap_angle(th4[:, :, :, 1:] - th4[:, :, :, :-1])), axis=(1, 3))
        iy0 = np.max(np.abs(wrap_angle(th4[:, 1:, :, :] - th4[:, :-1, :, :])), axis=(1, 3))
        mia0 = np.maximum(ix0, iy0)
        hot_l1 = (disp0 > l0_split_disp) | (mia0 > l0_split_ang) | (vstd0 > l0_split_vstd)
        l0_mask = hot_l1.copy()
        for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
            l0_mask |= np.roll(hot_l1, sh, axis=ax)
        if max_level == 1:
            state_l2 = np.ones((n2, n2), dtype=np.uint8)
            state_l1 = np.where(l0_mask, 2, 1).astype(np.uint8)
        else:
            warm_l1 = l0_mask | (disp0 > l1_merge_disp) | (mia0 > l1_split_ang) | (vstd0 > l1_merge_vstd)
            l2_hot = np.any(warm_l1.reshape(n2, 4, n2, 4), axis=(1, 3))
            state_l2 = l2_hot.astype(np.uint8)
            state_l1 = np.zeros((n1, n1), dtype=np.uint8)
            for y2 in range(n2):
                for x2 in range(n2):
                    if state_l2[y2, x2] == 1:
                        state_l1[y2 * 4 : (y2 + 1) * 4, x2 * 4 : (x2 + 1) * 4] = 1
            state_l1[l0_mask] = 2
            _enforce_2to1_balance(state_l2, state_l1)

    l2_leaves: Dict[Tuple[int, int], List[float]] = {}
    l1_leaves: Dict[Tuple[int, int], List[float]] = {}
    l0_blocks: Dict[Tuple[int, int], List[Any]] = {}

    for y2 in range(n2):
        for x2 in range(n2):
            if state_l2[y2, x2] == 0:
                ys = slice(y2 * 16, (y2 + 1) * 16)
                xs = slice(x2 * 16, (x2 + 1) * 16)
                sub_th = th0[ys, xs]
                tc = float(math.atan2(float(np.mean(np.sin(sub_th))), float(np.mean(np.cos(sub_th)))))
                vc = float(np.mean(v0[ys, xs]))
                kxi = float(np.mean(kx0[ys, x2 * 16 : (x2 + 1) * 16 - 1]))
                kyi = float(np.mean(ky0[y2 * 16 : (y2 + 1) * 16 - 1, xs]))
                rxi, ryi = medium.cell_interior_r(y2 * 16, x2 * 16, 16)
                l2_leaves[(y2, x2)] = [tc, vc, kxi, kyi, rxi, ryi]

    for y1 in range(n1):
        for x1 in range(n1):
            st = int(state_l1[y1, x1])
            if st == 1:
                ys = slice(y1 * 4, (y1 + 1) * 4)
                xs = slice(x1 * 4, (x1 + 1) * 4)
                sub_th = th0[ys, xs]
                tc = float(math.atan2(float(np.mean(np.sin(sub_th))), float(np.mean(np.cos(sub_th)))))
                vc = float(np.mean(v0[ys, xs]))
                kxi = float(np.mean(kx0[ys, x1 * 4 : (x1 + 1) * 4 - 1]))
                kyi = float(np.mean(ky0[y1 * 4 : (y1 + 1) * 4 - 1, xs]))
                rxi, ryi = medium.cell_interior_r(y1 * 4, x1 * 4, 4)
                l1_leaves[(y1, x1)] = [tc, vc, kxi, kyi, rxi, ryi]
            elif st == 2:
                ys = slice(y1 * 4, (y1 + 1) * 4)
                xs = slice(x1 * 4, (x1 + 1) * 4)
                if medium.is_uniform:
                    rx_in: Any = None
                    ry_in: Any = None
                else:
                    rx_in, ry_in, _, _, _, _ = medium.patch_4x4_bond_r(y1 * 4, x1 * 4, 1)
                l0_blocks[(y1, x1)] = [
                    th0[ys, xs].copy(),
                    v0[ys, xs].copy(),
                    kx0[ys, x1 * 4 : (x1 + 1) * 4 - 1].copy(),
                    ky0[y1 * 4 : (y1 + 1) * 4 - 1, xs].copy(),
                    rx_in,
                    ry_in,
                ]
    return state_l2, state_l1, l2_leaves, l1_leaves, l0_blocks


def run_sparse_3level_living(
    th0: np.ndarray,
    v0: np.ndarray,
    kx0: np.ndarray,
    ky0: np.ndarray,
    medium: LivingMedium,
    mass: float,
    gamma: float,
    eta_k: float,
    dt: float,
    n_steps: int,
    mode: str,
    max_level: int = 2,
    split_interval: int = 4,
    record_tree_trace: bool = False,
    forced_tree_trace: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    gt_snapshots: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    reverse_split_order: bool = False,
) -> Dict[str, Any]:
    """Run TRUE sparse active-cell / active-edge 3-level adaptive living wave lattice.

    Supported modes:
      - "kirchhoff_3lvl_kn" / "weighted_kirchhoff_kn": weighted Kirchhoff harmonic theta lift + uniform v (Delta T_kin == 0)
      - "unweighted_kirchhoff_kn" / "unweighted_kirchhoff_mm": unweighted uniform-Laplacian theta lift + uniform v
      - "kirchhoff_3lvl_full" / "kirchhoff_3lvl_full_mm": weighted harmonic theta lift + harmonic v lift (Delta T_kin > 0)
      - "rigid_3lvl_free" / "rigid_3lvl_mm": flat rigid theta & v lift
      - "kirchhoff_2lvl_kn": 2-level-only ablation (max_level=1, L0/L1 only, no L2 super-blocks)
      - "frozen_k_3lvl": weighted kinetic-neutral with dK/dt == 0
      - "static_init_mask": fixed initial 3-level tree (no adaptive transitions)
      - "uniform_l2": pure L2 super-blocks everywhere (256x coarsened)
    """
    L = int(th0.shape[0])
    if L % 16 != 0:
        raise ValueError(f"side_l must be divisible by 16, got {L}")
    n2 = L // 16
    n1 = L // 4

    if mode == "kirchhoff_2lvl_kn":
        max_level = 1

    use_kirch_th = mode in (
        "kirchhoff_3lvl_kn",
        "weighted_kirchhoff_kn",
        "unweighted_kirchhoff_kn",
        "unweighted_kirchhoff_mm",
        "kirchhoff_3lvl_full",
        "kirchhoff_3lvl_full_mm",
        "kirchhoff_2lvl_kn",
        "frozen_k_3lvl",
    )
    use_weighted_th = mode not in ("unweighted_kirchhoff_kn", "unweighted_kirchhoff_mm")
    use_kirch_v = mode in ("kirchhoff_3lvl_full", "kirchhoff_3lvl_full_mm")
    frozen_k = (mode == "frozen_k_3lvl")
    adaptive_mode = mode not in ("static_init_mask", "uniform_l2")
    eff_eta = 0.0 if frozen_k else eta_k

    # Hysteresis thresholds (joint phase + velocity criteria for L1<->L0 and L2<->L1)
    l0_split_disp = 0.036
    l0_split_ang = 0.22
    l0_split_vstd = 0.13
    l0_split_dv = 0.17
    l0_halo_disp = 0.020
    l0_halo_ang = 0.15
    l0_halo_vstd = 0.085
    l0_merge_disp = 0.011
    l0_merge_ang = 0.10
    l0_merge_vstd = 0.050

    l1_split_ang = 0.055  # per fine lattice spacing across L2->L1!
    l1_split_dv = 0.055
    l1_merge_disp = 0.008
    l1_merge_ang = 0.040
    l1_merge_vstd = 0.035
    min_dwell_steps = 8

    # 1 & 2. Isolated initialization (all temporary LxL / n1xn1 init arrays freed immediately upon return!)
    state_l2, state_l1, l2_leaves, l1_leaves, l0_blocks = _initialize_sparse_3level_state(
        th0, v0, kx0, ky0, medium, mode, max_level, forced_tree_trace,
        l0_split_disp, l0_split_ang, l0_split_vstd, l1_split_ang, l1_merge_disp, l1_merge_vstd,
    )
    seam_k_map: Dict[Tuple[bool, int, int, int], float] = {}

    tree_trace: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if record_tree_trace:
        tree_trace[-1] = (state_l2.copy(), state_l1.copy())

    # Active contiguous NumPy arrays (rebuilt ONLY on initial build and actual topology changes)
    # Managed in a mutable container dict `arr` for zero-overhead vectorized stepping.
    arr: Dict[str, Any] = {}

    def _compile_sparse_arrays(init_k_fields: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> None:
        """Pack active L0/L1/L2 leaves and inter-cell edges into compact contiguous 1D NumPy arrays."""
        l2_idx = np.full((n2, n2), -1, dtype=np.int32)
        l1_idx = np.full((n1, n1), -1, dtype=np.int32)
        l0_idx_map: Dict[Tuple[int, int], int] = {}

        sorted_l2 = sorted(l2_leaves.keys())
        sorted_l1 = sorted(l1_leaves.keys())
        sorted_l0 = sorted(l0_blocks.keys())

        n_l2 = len(sorted_l2)
        n_l1 = len(sorted_l1)
        n_l0_blk = len(sorted_l0)
        n_cells = n_l2 + n_l1 + 16 * n_l0_blk

        th_a = np.empty(n_cells, dtype=np.float64)
        v_a = np.empty(n_cells, dtype=np.float64)
        lvl_a = np.empty(n_cells, dtype=np.uint8)
        kix_a = np.empty(n_cells, dtype=np.float64)
        kiy_a = np.empty(n_cells, dtype=np.float64)
        rix_a = np.empty(n_cells, dtype=np.float64)
        riy_a = np.empty(n_cells, dtype=np.float64)

        cur = 0
        for y2, x2 in sorted_l2:
            st = l2_leaves[(y2, x2)]
            l2_idx[y2, x2] = cur
            th_a[cur], v_a[cur], kix_a[cur], kiy_a[cur], rix_a[cur], riy_a[cur] = st
            lvl_a[cur] = 2
            cur += 1
        for y1, x1 in sorted_l1:
            st = l1_leaves[(y1, x1)]
            l1_idx[y1, x1] = cur
            th_a[cur], v_a[cur], kix_a[cur], kiy_a[cur], rix_a[cur], riy_a[cur] = st
            lvl_a[cur] = 1
            cur += 1
        for y1, x1 in sorted_l0:
            blk = l0_blocks[(y1, x1)]
            l0_idx_map[(y1, x1)] = cur
            th_a[cur : cur + 16] = blk[0].ravel()
            v_a[cur : cur + 16] = blk[1].ravel()
            lvl_a[cur : cur + 16] = 0
            # L0 cells have cu=0, cw=0 (k_int unused, keep nominal 1.0 for safe division)
            kix_a[cur : cur + 16] = 1.0
            kiy_a[cur : cur + 16] = 1.0
            rix_a[cur : cur + 16] = medium.r_fast
            riy_a[cur : cur + 16] = medium.r_fast
            cur += 16

        # Build interior L0-L0 edges (vectorized over all refined L1 blocks!)
        n_l0_in = 24 * n_l0_blk
        in_u = np.empty(n_l0_in, dtype=np.int32)
        in_v = np.empty(n_l0_in, dtype=np.int32)
        in_k = np.empty(n_l0_in, dtype=np.float64)
        in_r = np.empty(n_l0_in, dtype=np.float64)
        in_isy = np.empty(n_l0_in, dtype=bool)
        if n_l0_blk > 0:
            bases = np.array([l0_idx_map[key] for key in sorted_l0], dtype=np.int32)
            # 12 horizontal interior edges per 4x4 block: (iy*4 + ix) -> (iy*4 + ix + 1)
            hu_off = np.array([iy * 4 + ix for iy in range(4) for ix in range(3)], dtype=np.int32)
            hv_off = hu_off + 1
            # 12 vertical interior edges per 4x4 block: (iy*4 + ix) -> ((iy+1)*4 + ix)
            vu_off = np.array([iy * 4 + ix for iy in range(3) for ix in range(4)], dtype=np.int32)
            vv_off = vu_off + 4
            n_h = 12 * n_l0_blk
            in_u[:n_h] = (bases[:, None] + hu_off[None, :]).ravel()
            in_v[:n_h] = (bases[:, None] + hv_off[None, :]).ravel()
            in_isy[:n_h] = False
            in_u[n_h:] = (bases[:, None] + vu_off[None, :]).ravel()
            in_v[n_h:] = (bases[:, None] + vv_off[None, :]).ravel()
            in_isy[n_h:] = True
            in_k[:n_h] = np.concatenate([l0_blocks[key][2].ravel() for key in sorted_l0])
            in_k[n_h:] = np.concatenate([l0_blocks[key][3].ravel() for key in sorted_l0])
            if medium.is_uniform:
                in_r[:] = medium.r_fast
            else:
                in_r[:n_h] = np.concatenate([l0_blocks[key][4].ravel() for key in sorted_l0])
                in_r[n_h:] = np.concatenate([l0_blocks[key][5].ravel() for key in sorted_l0])

        # Build inter-block seam edges (strictly visiting each active leaf's +x and +y borders)
        sm_u: List[int] = []
        sm_v: List[int] = []
        sm_k: List[float] = []
        sm_r: List[float] = []
        sm_mult: List[float] = []
        sm_cu: List[float] = []
        sm_cw: List[float] = []
        sm_invd: List[float] = []
        sm_isy: List[bool] = []
        sm_keys: List[Tuple[bool, int, int, int]] = []

        def _get_seam_k(key: Tuple[bool, int, int, int], r_val: float) -> float:
            if init_k_fields is not None:
                is_y_k, yf_k, xf_k, w_k = key
                kx_init, ky_init = init_k_fields
                kv = float(np.mean(kx_init[yf_k : yf_k + w_k, xf_k])) if not is_y_k else float(np.mean(ky_init[yf_k, xf_k : xf_k + w_k]))
                seam_k_map[key] = kv
                return kv
            if key in seam_k_map:
                return seam_k_map[key]
            # Fallback to local equilibrium if newly created without parent mapping
            kv = find_u1_clr_equilibrium(r_val, 1.0)
            seam_k_map[key] = kv
            return kv

        def _add_seam(u_id: int, v_id: int, lu: int, lv: int, is_y: bool, yf: int, xf: int, w: int) -> None:
            r_val = medium.face_mean_r(is_y, yf, xf, w)
            key = (is_y, yf, xf, w)
            kv = _get_seam_k(key, r_val)
            su = float(CELL_WIDTH_BY_LVL[lu])
            sv = float(CELL_WIDTH_BY_LVL[lv])
            sm_u.append(u_id)
            sm_v.append(v_id)
            sm_k.append(kv)
            sm_r.append(r_val)
            sm_mult.append(float(w))
            sm_cu.append(0.5 * (su - 1.0))
            sm_cw.append(0.5 * (sv - 1.0))
            sm_invd.append(2.0 / (su + sv))
            sm_isy.append(is_y)
            sm_keys.append(key)

        # (a) Active L2 leaves: +x border and +y border
        for y2, x2 in sorted_l2:
            u_id = int(l2_idx[y2, x2])
            # +x neighbor super-block
            x2_r = (x2 + 1) % n2
            xf = ((x2 + 1) * 16 - 1) % L
            if state_l2[y2, x2_r] == 0:
                _add_seam(u_id, int(l2_idx[y2, x2_r]), 2, 2, False, y2 * 16, xf, 16)
            else:
                # 2:1 balance guarantees all 4 border L1 children are active L1 leaves!
                x1_r = x2_r * 4
                for dy in range(4):
                    y1_r = y2 * 4 + dy
                    _add_seam(u_id, int(l1_idx[y1_r, x1_r]), 2, 1, False, y1_r * 4, xf, 4)
            # +y neighbor super-block
            y2_d = (y2 + 1) % n2
            yf = ((y2 + 1) * 16 - 1) % L
            if state_l2[y2_d, x2] == 0:
                _add_seam(u_id, int(l2_idx[y2_d, x2]), 2, 2, True, yf, x2 * 16, 16)
            else:
                y1_d = y2_d * 4
                for dx in range(4):
                    x1_d = x2 * 4 + dx
                    _add_seam(u_id, int(l1_idx[y1_d, x1_d]), 2, 1, True, yf, x1_d * 4, 4)

        # (b) Active L1 leaves: +x border and +y border
        for y1, x1 in sorted_l1:
            u_id = int(l1_idx[y1, x1])
            # +x neighbor L1 block
            x1_r = (x1 + 1) % n1
            xf = ((x1 + 1) * 4 - 1) % L
            st_r = int(state_l1[y1, x1_r])
            if st_r == 0:
                _add_seam(u_id, int(l2_idx[y1 // 4, x1_r // 4]), 1, 2, False, y1 * 4, xf, 4)
            elif st_r == 1:
                _add_seam(u_id, int(l1_idx[y1, x1_r]), 1, 1, False, y1 * 4, xf, 4)
            else:
                base_r = l0_idx_map[(y1, x1_r)]
                for iy in range(4):
                    _add_seam(u_id, base_r + iy * 4, 1, 0, False, y1 * 4 + iy, xf, 1)
            # +y neighbor L1 block
            y1_d = (y1 + 1) % n1
            yf = ((y1 + 1) * 4 - 1) % L
            st_d = int(state_l1[y1_d, x1])
            if st_d == 0:
                _add_seam(u_id, int(l2_idx[y1_d // 4, x1 // 4]), 1, 2, True, yf, x1 * 4, 4)
            elif st_d == 1:
                _add_seam(u_id, int(l1_idx[y1_d, x1]), 1, 1, True, yf, x1 * 4, 4)
            else:
                base_d = l0_idx_map[(y1_d, x1)]
                for ix in range(4):
                    _add_seam(u_id, base_d + ix, 1, 0, True, yf, x1 * 4 + ix, 1)

        # (c) Refined L1 blocks (holding 16 L0 sites): +x border and +y border
        for y1, x1 in sorted_l0:
            base_u = l0_idx_map[(y1, x1)]
            # +x neighbor L1 block (2:1 balance guarantees st_r in {1, 2})
            x1_r = (x1 + 1) % n1
            xf = ((x1 + 1) * 4 - 1) % L
            st_r = int(state_l1[y1, x1_r])
            if st_r == 1:
                v_id = int(l1_idx[y1, x1_r])
                for iy in range(4):
                    _add_seam(base_u + iy * 4 + 3, v_id, 0, 1, False, y1 * 4 + iy, xf, 1)
            else:
                base_r = l0_idx_map[(y1, x1_r)]
                for iy in range(4):
                    _add_seam(base_u + iy * 4 + 3, base_r + iy * 4, 0, 0, False, y1 * 4 + iy, xf, 1)
            # +y neighbor L1 block (2:1 balance guarantees st_d in {1, 2})
            y1_d = (y1 + 1) % n1
            yf = ((y1 + 1) * 4 - 1) % L
            st_d = int(state_l1[y1_d, x1])
            if st_d == 1:
                v_id = int(l1_idx[y1_d, x1])
                for ix in range(4):
                    _add_seam(base_u + 12 + ix, v_id, 0, 1, True, yf, x1 * 4 + ix, 1)
            else:
                base_d = l0_idx_map[(y1_d, x1)]
                for ix in range(4):
                    _add_seam(base_u + 12 + ix, base_d + ix, 0, 0, True, yf, x1 * 4 + ix, 1)

        # Concatenate interior L0-L0 edges + inter-block seam edges
        n_sm = len(sm_u)
        n_e = n_l0_in + n_sm
        e_u = np.empty(n_e, dtype=np.int32)
        e_v = np.empty(n_e, dtype=np.int32)
        e_k = np.empty(n_e, dtype=np.float64)
        e_r = np.empty(n_e, dtype=np.float64)
        e_mult = np.ones(n_e, dtype=np.float64)
        e_cu = np.zeros(n_e, dtype=np.float64)
        e_cw = np.zeros(n_e, dtype=np.float64)
        e_invd = np.ones(n_e, dtype=np.float64)
        e_isy = np.empty(n_e, dtype=bool)
        if n_l0_in > 0:
            e_u[:n_l0_in] = in_u
            e_v[:n_l0_in] = in_v
            e_k[:n_l0_in] = in_k
            e_r[:n_l0_in] = in_r
            e_isy[:n_l0_in] = in_isy
        if n_sm > 0:
            e_u[n_l0_in:] = np.array(sm_u, dtype=np.int32)
            e_v[n_l0_in:] = np.array(sm_v, dtype=np.int32)
            e_k[n_l0_in:] = np.array(sm_k, dtype=np.float64)
            e_r[n_l0_in:] = np.array(sm_r, dtype=np.float64)
            e_mult[n_l0_in:] = np.array(sm_mult, dtype=np.float64)
            e_cu[n_l0_in:] = np.array(sm_cu, dtype=np.float64)
            e_cw[n_l0_in:] = np.array(sm_cw, dtype=np.float64)
            e_invd[n_l0_in:] = np.array(sm_invd, dtype=np.float64)
            e_isy[n_l0_in:] = np.array(sm_isy, dtype=bool)

        two_over_rix_v: Any = (2.0 / medium.r_fast) if medium.is_uniform else (2.0 / rix_a)
        two_over_riy_v: Any = (2.0 / medium.r_fast) if medium.is_uniform else (2.0 / riy_a)
        two_over_er_v: Any = (2.0 / medium.r_fast) if medium.is_uniform else (2.0 / e_r)
        arr.clear()
        arr.update(
            {
                "th": th_a,
                "v": v_a,
                "lvl": lvl_a,
                "inv_m": (1.0 / (mass * CELL_MASS_MULT_BY_LVL))[lvl_a],
                "kix": kix_a,
                "kiy": kiy_a,
                "two_over_rix": two_over_rix_v,
                "two_over_riy": two_over_riy_v,
                "is_coarse_cell": (lvl_a > 0),
                "e_u": e_u,
                "e_v": e_v,
                "e_k": e_k,
                "two_over_er": two_over_er_v,
                "e_mult": e_mult,
                "e_cu": e_cu,
                "e_cw": e_cw,
                "e_invd": e_invd,
                "e_isy": e_isy,
                "e_has_cu": (e_cu > 0.0),
                "e_has_cw": (e_cw > 0.0),
                "n_l0_in": n_l0_in,
                "n_l2": n_l2,
                "n_l1": n_l1,
                "n_l0_blk": n_l0_blk,
                "sorted_l2": sorted_l2,
                "sorted_l1": sorted_l1,
                "sorted_l0": sorted_l0,
                "l2_idx": l2_idx,
                "l1_idx": l1_idx,
                "l0_idx_map": l0_idx_map,
                "sm_keys": sm_keys,
            }
        )

    def _sync_arrays_back_to_dicts() -> None:
        """Write evolved contiguous 1D arrays back to sparse leaf/seam dictionaries prior to topology change."""
        th_a, v_a = arr["th"], arr["v"]
        kix_a, kiy_a = arr["kix"], arr["kiy"]
        l2_idx, l1_idx, l0_idx_map = arr["l2_idx"], arr["l1_idx"], arr["l0_idx_map"]
        for y2, x2 in arr["sorted_l2"]:
            idx = int(l2_idx[y2, x2])
            st = l2_leaves[(y2, x2)]
            st[0], st[1], st[2], st[3] = float(th_a[idx]), float(v_a[idx]), float(kix_a[idx]), float(kiy_a[idx])
        for y1, x1 in arr["sorted_l1"]:
            idx = int(l1_idx[y1, x1])
            st = l1_leaves[(y1, x1)]
            st[0], st[1], st[2], st[3] = float(th_a[idx]), float(v_a[idx]), float(kix_a[idx]), float(kiy_a[idx])
        n_l0_blk = arr["n_l0_blk"]
        if n_l0_blk > 0:
            n_h = 12 * n_l0_blk
            ek_h = arr["e_k"][:n_h].reshape(n_l0_blk, 4, 3)
            ek_v = arr["e_k"][n_h : arr["n_l0_in"]].reshape(n_l0_blk, 3, 4)
            for bi, key in enumerate(arr["sorted_l0"]):
                base = l0_idx_map[key]
                blk = l0_blocks[key]
                blk[0] = th_a[base : base + 16].reshape(4, 4).copy()
                blk[1] = v_a[base : base + 16].reshape(4, 4).copy()
                blk[2] = ek_h[bi].copy()
                blk[3] = ek_v[bi].copy()
        seam_k_map.clear()
        ek_sm = arr["e_k"][arr["n_l0_in"] :]
        for idx_s, skey in enumerate(arr["sm_keys"]):
            seam_k_map[skey] = float(ek_sm[idx_s])

    total_bond_evals = 0

    def _compute_forces(th_a: np.ndarray, kix_a: np.ndarray, kiy_a: np.ndarray, ek_a: np.ndarray) -> np.ndarray:
        nonlocal total_bond_evals
        total_bond_evals += int(ek_a.size)
        n_c = th_a.size
        e_u, e_v = arr["e_u"], arr["e_v"]
        j_s = log_i0(ek_a)
        # Fast computation of series conductance g_eff across all edges (L0-L0 has cu=cw=0 -> g_eff = j_s)
        denom = 1.0 / np.maximum(j_s, 1e-12)
        if arr["n_l2"] > 0 or arr["n_l1"] > 0:
            jix = log_i0(kix_a)
            jiy = log_i0(kiy_a)
            e_isy = arr["e_isy"]
            e_cu = arr["e_cu"]
            e_cw = arr["e_cw"]
            if np.any(arr["e_has_cu"]):
                ju = np.where(e_isy, jiy[e_u], jix[e_u])
                denom = denom + e_cu / np.maximum(ju, 1e-12)
            if np.any(arr["e_has_cw"]):
                jv = np.where(e_isy, jiy[e_v], jix[e_v])
                denom = denom + e_cw / np.maximum(jv, 1e-12)
        fe = (arr["e_mult"] / denom) * np.sin(th_a[e_v] - th_a[e_u])
        return (np.bincount(e_u, weights=fe, minlength=n_c) - np.bincount(e_v, weights=fe, minlength=n_c)) * arr["inv_m"]

    def _tree_mechanical_energy() -> Tuple[float, float]:
        """Exact force-consistent mixed-tree elastic potential (zero at alignment) + total kinetic energy."""
        th_a, v_a, lvl_a = arr["th"], arr["v"], arr["lvl"]
        e_u, e_v, ek_a = arr["e_u"], arr["e_v"], arr["e_k"]
        m_cells = mass * CELL_MASS_MULT_BY_LVL[lvl_a]
        e_kin = 0.5 * float(np.sum(m_cells * v_a * v_a))
        j_s = log_i0(ek_a)
        denom = 1.0 / np.maximum(j_s, 1e-12)
        if arr["n_l2"] > 0 or arr["n_l1"] > 0:
            jix = log_i0(arr["kix"])
            jiy = log_i0(arr["kiy"])
            e_isy = arr["e_isy"]
            if np.any(arr["e_has_cu"]):
                ju = np.where(e_isy, jiy[e_u], jix[e_u])
                denom = denom + arr["e_cu"] / np.maximum(ju, 1e-12)
            if np.any(arr["e_has_cw"]):
                jv = np.where(e_isy, jiy[e_v], jix[e_v])
                denom = denom + arr["e_cw"] / np.maximum(jv, 1e-12)
        g_eff = arr["e_mult"] / denom
        e_pot = float(np.sum(g_eff * (1.0 - np.cos(wrap_angle(th_a[e_v] - th_a[e_u])))))
        return e_pot, e_kin

    def _release_l0_staging_arrays() -> None:
        """Release duplicate L0 per-block staging arrays during stepping (packed live state lives solely in `arr`)."""
        for blk in l0_blocks.values():
            blk[0] = None
            blk[1] = None
            blk[2] = None
            blk[3] = None

    def _current_state_bytes() -> int:
        """Zero-omission live byte footprint of ALL persistent NumPy arrays retained across stepping."""
        b_packed = sum(int(val.nbytes) for val in arr.values() if isinstance(val, np.ndarray))
        b_l0_retained = sum(
            int(item.nbytes)
            for blk in l0_blocks.values()
            for item in blk
            if isinstance(item, np.ndarray)
        )
        b_ctrl = int(
            f_cur.nbytes
            + state_l2.nbytes
            + state_l1.nbytes
            + last_switch_l2.nbytes
            + last_switch_l1.nbytes
        )
        b_diag = int(
            ever_l2.nbytes
            + was_l2_then_l1.nbytes
            + was_l2_then_l0.nbytes
            + completed_cfc_l2.nbytes
            + completed_full_rec.nbytes
            + ever_l1_coarse.nbytes
            + was_l1_then_l0.nbytes
            + completed_cfc_l1.nbytes
        )
        return b_packed + b_l0_retained + b_ctrl + b_diag

    # Compile initial sparse state, release duplicate L0 staging arrays, and drop dense LxL input references!
    _compile_sparse_arrays(init_k_fields=(kx0, ky0))
    _release_l0_staging_arrays()
    del th0, v0, kx0, ky0

    # Lifecycle & telemetry tracking (enforcing min_dwell_steps = 8 from the very first transition!)
    last_switch_l2 = np.full((n2, n2), -1, dtype=np.int64)
    last_switch_l1 = np.full((n1, n1), -1, dtype=np.int64)
    ever_l2 = (state_l2 == 0).copy()
    was_l2_then_l1 = np.zeros((n2, n2), dtype=bool)
    was_l2_then_l0 = np.zeros((n2, n2), dtype=bool)
    completed_cfc_l2 = np.zeros((n2, n2), dtype=bool)
    completed_full_rec = np.zeros((n2, n2), dtype=bool)

    ever_l1_coarse = (state_l1 != 2).copy()
    was_l1_then_l0 = np.zeros((n1, n1), dtype=bool)
    completed_cfc_l1 = np.zeros((n1, n1), dtype=bool)

    n_splits_l2_l1 = 0
    n_splits_l1_l0 = 0
    n_merges_l0_l1 = 0
    n_merges_l1_l2 = 0
    dwell_times: List[int] = []
    kkt_th_resids: List[float] = []
    kkt_v_resids: List[float] = []
    mom_lift_resids: List[float] = []
    split_pot_jumps_l2_l1: List[float] = []
    split_kin_jumps_l2_l1: List[float] = []
    split_pot_jumps_l1_l0: List[float] = []
    split_kin_jumps_l1_l0: List[float] = []
    split_cf_w_e: List[float] = []
    split_cf_u_e: List[float] = []
    split_cf_f_e: List[float] = []
    split_cf_r_e: List[float] = []
    split_if_w_e: List[float] = []
    split_if_u_e: List[float] = []
    split_if_r_e: List[float] = []

    active_dof_trace: List[float] = []
    state_bytes_trace: List[int] = []
    all_invariants_ok = True

    c1 = math.exp(-0.5 * gamma * dt)
    c2 = 0.5 * dt if gamma == 0.0 else (1.0 - c1) / gamma
    f_cur = _compute_forces(arr["th"], arr["kix"], arr["kiy"], arr["e_k"])

    # Helper to compute coarse macro state on the compact (n1, n1) L1 grid (ONLY ~1K-4K elements!)
    def _macro_l1_grid() -> Tuple[np.ndarray, np.ndarray]:
        m_th = np.empty((n1, n1), dtype=np.float64)
        m_v = np.empty((n1, n1), dtype=np.float64)
        for (y2, x2), st in l2_leaves.items():
            m_th[y2 * 4 : (y2 + 1) * 4, x2 * 4 : (x2 + 1) * 4] = st[0]
            m_v[y2 * 4 : (y2 + 1) * 4, x2 * 4 : (x2 + 1) * 4] = st[1]
        for (y1, x1), st in l1_leaves.items():
            m_th[y1, x1] = st[0]
            m_v[y1, x1] = st[1]
        for (y1, x1), blk in l0_blocks.items():
            m_th[y1, x1] = math.atan2(float(np.mean(np.sin(blk[0]))), float(np.mean(np.cos(blk[0]))))
            m_v[y1, x1] = float(np.mean(blk[1]))
        return m_th, m_v

    def _macro_l2_grid(m_th1: np.ndarray, m_v1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t4 = m_th1.reshape(n2, 4, n2, 4)
        v4 = m_v1.reshape(n2, 4, n2, 4)
        m_th2 = np.arctan2(np.mean(np.sin(t4), axis=(1, 3)), np.mean(np.cos(t4), axis=(1, 3)))
        m_v2 = np.mean(v4, axis=(1, 3))
        for (y2, x2), st in l2_leaves.items():
            m_th2[y2, x2] = st[0]
            m_v2[y2, x2] = st[1]
        return m_th2, m_v2

    def _get_l2_boundary_fields(
        y2: int,
        x2: int,
        m_th1: np.ndarray,
        m_v1: np.ndarray,
        m_th2: np.ndarray,
        m_v2: np.ndarray,
        old_s2: np.ndarray,
        old_l2: Dict[Tuple[int, int], List[float]],
        old_sm: Dict[Tuple[bool, int, int, int], float],
        j_int_p_x: float,
        j_int_p_y: float,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        tc, vc = float(m_th2[y2, x2]), float(m_v2[y2, x2])
        x2_l, x2_r = (x2 - 1) % n2, (x2 + 1) % n2
        y2_u, y2_d = (y2 - 1) % n2, (y2 + 1) % n2
        off_t = (np.arange(4, dtype=np.float64) - 1.5) / 4.0

        def _frac_l2(is_y: bool, ny2: int, nx2: int, yf: int, xf: int) -> float:
            if (not use_weighted_th) or medium.is_uniform:
                return 2.5 / 4.0
            jp = j_int_p_y if is_y else j_int_p_x
            st_q = old_l2.get((ny2, nx2))
            if st_q is None:
                return 2.5 / 4.0
            jq = float(log_i0(st_q[3] if is_y else st_q[2]))
            ks = old_sm.get((is_y, yf, xf, 16), st_q[3] if is_y else st_q[2])
            js = float(log_i0(ks))
            num = 7.5 / max(jp, 1e-12) + 1.0 / max(js, 1e-12) + 1.5 / max(jq, 1e-12)
            den = 7.5 / max(jp, 1e-12) + 1.0 / max(js, 1e-12) + 7.5 / max(jq, 1e-12)
            return num / den

        def _c2_th_y(ny2: int, nx2: int, xf: int) -> np.ndarray:
            fc = _frac_l2(False, ny2, nx2, y2 * 16, xf)
            c0 = tc + fc * float(wrap_angle(m_th2[ny2, nx2] - tc))
            sy = 0.5 * (
                float(wrap_angle(m_th2[(ny2 + 1) % n2, nx2] - m_th2[ny2, nx2]))
                - float(wrap_angle(m_th2[(ny2 - 1) % n2, nx2] - m_th2[ny2, nx2]))
            )
            return c0 + off_t * sy

        def _c2_th_x(ny2: int, nx2: int, yf: int) -> np.ndarray:
            fc = _frac_l2(True, ny2, nx2, yf, x2 * 16)
            c0 = tc + fc * float(wrap_angle(m_th2[ny2, nx2] - tc))
            sx = 0.5 * (
                float(wrap_angle(m_th2[ny2, (nx2 + 1) % n2] - m_th2[ny2, nx2]))
                - float(wrap_angle(m_th2[ny2, (nx2 - 1) % n2] - m_th2[ny2, nx2]))
            )
            return c0 + off_t * sx

        def _c2_v_y(ny2: int, nx2: int) -> np.ndarray:
            c0 = vc + (2.5 / 4.0) * (float(m_v2[ny2, nx2]) - vc)
            sy = 0.5 * (float(m_v2[(ny2 + 1) % n2, nx2]) - float(m_v2[(ny2 - 1) % n2, nx2]))
            return c0 + off_t * sy

        def _c2_v_x(ny2: int, nx2: int) -> np.ndarray:
            c0 = vc + (2.5 / 4.0) * (float(m_v2[ny2, nx2]) - vc)
            sx = 0.5 * (float(m_v2[ny2, (nx2 + 1) % n2]) - float(m_v2[ny2, (nx2 - 1) % n2]))
            return c0 + off_t * sx

        ys1 = slice(y2 * 4, (y2 + 1) * 4)
        xs1 = slice(x2 * 4, (x2 + 1) * 4)
        xf_l = (x2 * 16 - 1) % L
        xf_r = ((x2 + 1) * 16 - 1) % L
        yf_u = (y2 * 16 - 1) % L
        yf_d = ((y2 + 1) * 16 - 1) % L
        pl = m_th1[ys1, (x2_l + 1) * 4 - 1].copy() if old_s2[y2, x2_l] == 1 else _c2_th_y(y2, x2_l, xf_l)
        pr = m_th1[ys1, x2_r * 4].copy() if old_s2[y2, x2_r] == 1 else _c2_th_y(y2, x2_r, xf_r)
        pu = m_th1[(y2_u + 1) * 4 - 1, xs1].copy() if old_s2[y2_u, x2] == 1 else _c2_th_x(y2_u, x2, yf_u)
        pd = m_th1[y2_d * 4, xs1].copy() if old_s2[y2_d, x2] == 1 else _c2_th_x(y2_d, x2, yf_d)

        wl = m_v1[ys1, (x2_l + 1) * 4 - 1].copy() if old_s2[y2, x2_l] == 1 else _c2_v_y(y2, x2_l)
        wr = m_v1[ys1, x2_r * 4].copy() if old_s2[y2, x2_r] == 1 else _c2_v_y(y2, x2_r)
        wu = m_v1[(y2_u + 1) * 4 - 1, xs1].copy() if old_s2[y2_u, x2] == 1 else _c2_v_x(y2_u, x2)
        wd = m_v1[y2_d * 4, xs1].copy() if old_s2[y2_d, x2] == 1 else _c2_v_x(y2_d, x2)
        return (pl, pr, pu, pd), (wl, wr, wu, wd)

    def _get_l1_boundary_fields(
        y1: int,
        x1: int,
        m_th1: np.ndarray,
        m_v1: np.ndarray,
        old_s1: np.ndarray,
        old_l0: Dict[Tuple[int, int], List[np.ndarray]],
        old_l1: Dict[Tuple[int, int], List[float]],
        old_sm: Dict[Tuple[bool, int, int, int], float],
        j_int_p_x: float,
        j_int_p_y: float,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        tc, vc = float(m_th1[y1, x1]), float(m_v1[y1, x1])
        x1_l, x1_r = (x1 - 1) % n1, (x1 + 1) % n1
        y1_u, y1_d = (y1 - 1) % n1, (y1 + 1) % n1
        off_t = (np.arange(4, dtype=np.float64) - 1.5) / 4.0

        def _frac_l1(is_y: bool, ny1: int, nx1: int, yf: int, xf: int) -> float:
            if (not use_weighted_th) or medium.is_uniform:
                return 2.5 / 4.0
            jp = j_int_p_y if is_y else j_int_p_x
            st_q = old_l1.get((ny1, nx1))
            if st_q is None:
                return 2.5 / 4.0
            jq = float(log_i0(st_q[3] if is_y else st_q[2]))
            ks = old_sm.get((is_y, yf, xf, 4), st_q[3] if is_y else st_q[2])
            js = float(log_i0(ks))
            num = 1.5 / max(jp, 1e-12) + 1.0 / max(js, 1e-12)
            den = num + 1.5 / max(jq, 1e-12)
            return num / den

        def _c1_th_y(ny1: int, nx1: int, xf: int) -> np.ndarray:
            fc = _frac_l1(False, ny1, nx1, y1 * 4, xf)
            c0 = tc + fc * float(wrap_angle(m_th1[ny1, nx1] - tc))
            sy = 0.5 * (
                float(wrap_angle(m_th1[(ny1 + 1) % n1, nx1] - m_th1[ny1, nx1]))
                - float(wrap_angle(m_th1[(ny1 - 1) % n1, nx1] - m_th1[ny1, nx1]))
            )
            return c0 + off_t * sy

        def _c1_th_x(ny1: int, nx1: int, yf: int) -> np.ndarray:
            fc = _frac_l1(True, ny1, nx1, yf, x1 * 4)
            c0 = tc + fc * float(wrap_angle(m_th1[ny1, nx1] - tc))
            sx = 0.5 * (
                float(wrap_angle(m_th1[ny1, (nx1 + 1) % n1] - m_th1[ny1, nx1]))
                - float(wrap_angle(m_th1[ny1, (nx1 - 1) % n1] - m_th1[ny1, nx1]))
            )
            return c0 + off_t * sx

        def _c1_v_y(ny1: int, nx1: int) -> np.ndarray:
            c0 = vc + (2.5 / 4.0) * (float(m_v1[ny1, nx1]) - vc)
            sy = 0.5 * (float(m_v1[(ny1 + 1) % n1, nx1]) - float(m_v1[(ny1 - 1) % n1, nx1]))
            return c0 + off_t * sy

        def _c1_v_x(ny1: int, nx1: int) -> np.ndarray:
            c0 = vc + (2.5 / 4.0) * (float(m_v1[ny1, nx1]) - vc)
            sx = 0.5 * (float(m_v1[ny1, (nx1 + 1) % n1]) - float(m_v1[ny1, (nx1 - 1) % n1]))
            return c0 + off_t * sx

        xf_l = (x1 * 4 - 1) % L
        xf_r = ((x1 + 1) * 4 - 1) % L
        yf_u = (y1 * 4 - 1) % L
        yf_d = ((y1 + 1) * 4 - 1) % L
        pl = old_l0[(y1, x1_l)][0][:, 3].copy() if old_s1[y1, x1_l] == 2 else _c1_th_y(y1, x1_l, xf_l)
        pr = old_l0[(y1, x1_r)][0][:, 0].copy() if old_s1[y1, x1_r] == 2 else _c1_th_y(y1, x1_r, xf_r)
        pu = old_l0[(y1_u, x1)][0][3, :].copy() if old_s1[y1_u, x1] == 2 else _c1_th_x(y1_u, x1, yf_u)
        pd = old_l0[(y1_d, x1)][0][0, :].copy() if old_s1[y1_d, x1] == 2 else _c1_th_x(y1_d, x1, yf_d)

        wl = old_l0[(y1, x1_l)][1][:, 3].copy() if old_s1[y1, x1_l] == 2 else _c1_v_y(y1, x1_l)
        wr = old_l0[(y1, x1_r)][1][:, 0].copy() if old_s1[y1, x1_r] == 2 else _c1_v_y(y1, x1_r)
        wu = old_l0[(y1_u, x1)][1][3, :].copy() if old_s1[y1_u, x1] == 2 else _c1_v_x(y1_u, x1)
        wd = old_l0[(y1_d, x1)][1][0, :].copy() if old_s1[y1_d, x1] == 2 else _c1_v_x(y1_d, x1)
        return (pl, pr, pu, pd), (wl, wr, wu, wd)

    def _scale_child_k(k_parent: float, r_parent: float, r_child: np.ndarray) -> np.ndarray:
        if medium.is_uniform:
            return np.full_like(r_child, max(k_parent, 1e-4), dtype=np.float64)
        k_eq_p = max(find_u1_clr_equilibrium(r_parent, 1.0), 1e-4)
        k_eq_c = medium.k_eq_approx_array(r_child)
        return np.maximum(k_parent * (k_eq_c / k_eq_p), 1e-4)

    def _resolve_perimeter_k(
        old_sm: Dict[Tuple[bool, int, int, int], float],
        is_y: bool,
        y0_f: int,
        x0_f: int,
        child_w: int,
        parent_w: int,
        r_child: np.ndarray,
        k_fallback: float,
    ) -> np.ndarray:
        """Resolve exact existing finer seam bonds first; only scale parent seam when neighbor is not yet finer."""
        child_keys = [
            (is_y, (y0_f + i * child_w) % L, x0_f, child_w)
            if not is_y
            else (is_y, y0_f, (x0_f + i * child_w) % L, child_w)
            for i in range(4)
        ]
        if all(ck in old_sm for ck in child_keys):
            return np.array([old_sm[ck] for ck in child_keys], dtype=np.float64)
        parent_key = (is_y, y0_f, x0_f, parent_w)
        k_p = old_sm.get(parent_key, k_fallback)
        return _scale_child_k(k_p, medium.face_mean_r(is_y, y0_f, x0_f, parent_w), r_child)

    def _step_sparse_once() -> None:
        nonlocal f_cur
        th_a = arr["th"]
        v_a = arr["v"]
        kix_a = arr["kix"]
        kiy_a = arr["kiy"]
        ek_a = arr["e_k"]
        e_u = arr["e_u"]
        e_v = arr["e_v"]

        # 2nd-order exponential-damping Velocity-Verlet Strang step
        vh = c1 * v_a + c2 * f_cur
        th_new = th_a + dt * vh
        if eff_eta > 0.0:
            th_mid = 0.5 * (th_a + th_new)
            c_e = np.cos(wrap_angle(th_mid[e_v] - th_mid[e_u]) * arr["e_invd"])
            two_er = arr["two_over_er"]
            ek_mid = ek_a + 0.5 * dt * eff_eta * (c_e * bessel_r1(ek_a) - two_er * ek_a)
            ek_new = ek_a + dt * eff_eta * (c_e * bessel_r1(ek_mid) - two_er * ek_mid)
            # Coarse-cell interior bonds evolve under local living CliffordCLR (c_int = 1)
            cm = arr["is_coarse_cell"]
            if np.any(cm):
                kix_c = kix_a[cm]
                kiy_c = kiy_a[cm]
                trx = arr["two_over_rix"] if medium.is_uniform else arr["two_over_rix"][cm]
                try_ = arr["two_over_riy"] if medium.is_uniform else arr["two_over_riy"][cm]
                kix_m = kix_c + 0.5 * dt * eff_eta * (bessel_r1(kix_c) - trx * kix_c)
                kiy_m = kiy_c + 0.5 * dt * eff_eta * (bessel_r1(kiy_c) - try_ * kiy_c)
                kix_a[cm] = kix_c + dt * eff_eta * (bessel_r1(kix_m) - trx * kix_m)
                kiy_a[cm] = kiy_c + dt * eff_eta * (bessel_r1(kiy_m) - try_ * kiy_m)
            arr["e_k"] = ek_new
        arr["th"] = th_new
        f_new = _compute_forces(arr["th"], arr["kix"], arr["kiy"], arr["e_k"])
        arr["v"] = c1 * vh + c2 * f_new
        f_cur = f_new


    def _run_transition_step(step: int) -> None:
        nonlocal f_cur, n_splits_l2_l1, n_splits_l1_l0, n_merges_l0_l1, n_merges_l1_l2, all_invariants_ok
        _sync_arrays_back_to_dicts()
        m_th1, m_v1 = _macro_l1_grid()
        m_th2, m_v2 = _macro_l2_grid(m_th1, m_v1)

        if forced_tree_trace is not None and (step in forced_tree_trace):
            tgt_s2, tgt_s1 = forced_tree_trace[step]
            l2_to_split = (state_l2 == 0) & (tgt_s2 == 1)
            l1_to_split = (state_l1 == 1) & (tgt_s1 == 2)
            # Note: if an L2 splits directly into L0 on the same step in forced_tree_trace
            l1_to_split_from_new_l2 = (state_l1 == 0) & (tgt_s1 == 2)
            l0_to_merge = (state_l1 == 2) & (tgt_s1 != 2)
            l2_to_merge = (state_l2 == 1) & (tgt_s2 == 0)
        else:
            # 1. Evaluate refined L0 blocks (only active refined blocks!)
            hot_l0 = np.zeros((n1, n1), dtype=bool)
            warm_l0 = np.zeros((n1, n1), dtype=bool)
            calm_l0 = np.zeros((n1, n1), dtype=bool)
            for (y1, x1), blk in l0_blocks.items():
                p_th, p_v = blk[0], blk[1]
                disp = 1.0 - math.hypot(float(np.mean(np.cos(p_th))), float(np.mean(np.sin(p_th))))
                vstd = float(np.std(p_v))
                mia = max(
                    float(np.max(np.abs(wrap_angle(p_th[:, 1:] - p_th[:, :-1])))),
                    float(np.max(np.abs(wrap_angle(p_th[1:, :] - p_th[:-1, :])))),
                )
                is_hot = (disp > l0_split_disp) or (mia > l0_split_ang) or (vstd > l0_split_vstd)
                is_warm = is_hot or (disp > l0_halo_disp) or (mia > l0_halo_ang) or (vstd > l0_halo_vstd)
                hot_l0[y1, x1] = is_hot
                warm_l0[y1, x1] = is_warm
                calm_l0[y1, x1] = (not is_warm) and (disp < l0_merge_disp) and (mia < l0_merge_ang) and (vstd < l0_merge_vstd)

            adj_hot_l0 = (
                np.roll(hot_l0, 1, axis=0)
                | np.roll(hot_l0, -1, axis=0)
                | np.roll(hot_l0, 1, axis=1)
                | np.roll(hot_l0, -1, axis=1)
            )
            hold_l0 = (
                warm_l0
                | np.roll(warm_l0, 1, axis=0)
                | np.roll(warm_l0, -1, axis=0)
                | np.roll(warm_l0, 1, axis=1)
                | np.roll(warm_l0, -1, axis=1)
            )

            # Gradients on the compact L1 grid
            g1_x = np.maximum(
                np.abs(wrap_angle(np.roll(m_th1, -1, axis=1) - m_th1)),
                np.abs(wrap_angle(np.roll(m_th1, 1, axis=1) - m_th1)),
            ) / 4.0
            g1_y = np.maximum(
                np.abs(wrap_angle(np.roll(m_th1, -1, axis=0) - m_th1)),
                np.abs(wrap_angle(np.roll(m_th1, 1, axis=0) - m_th1)),
            ) / 4.0
            max_g1 = np.maximum(g1_x, g1_y)
            dv1_x = np.maximum(np.abs(np.roll(m_v1, -1, axis=1) - m_v1), np.abs(np.roll(m_v1, 1, axis=1) - m_v1)) / 4.0
            dv1_y = np.maximum(np.abs(np.roll(m_v1, -1, axis=0) - m_v1), np.abs(np.roll(m_v1, 1, axis=0) - m_v1)) / 4.0
            max_dv1 = np.maximum(dv1_x, dv1_y)

            # Candidate L1 -> L0 splits (dwell >= min_dwell_steps)
            cand_l1_split = (
                (state_l1 == 1)
                & ((step - last_switch_l1) >= min_dwell_steps)
                & (adj_hot_l0 | (max_g1 > l0_split_ang) | (max_dv1 > l0_split_dv))
            )

            # Candidate L2 -> L1 splits (max_level == 2 only)
            l2_to_split = np.zeros((n2, n2), dtype=bool)
            l1_to_split_from_new_l2 = np.zeros((n1, n1), dtype=bool)
            if max_level == 2:
                g2_x = np.maximum(
                    np.abs(wrap_angle(np.roll(m_th2, -1, axis=1) - m_th2)),
                    np.abs(wrap_angle(np.roll(m_th2, 1, axis=1) - m_th2)),
                ) / 16.0
                g2_y = np.maximum(
                    np.abs(wrap_angle(np.roll(m_th2, -1, axis=0) - m_th2)),
                    np.abs(wrap_angle(np.roll(m_th2, 1, axis=0) - m_th2)),
                ) / 16.0
                max_g2 = np.maximum(g2_x, g2_y)
                dv2_x = np.maximum(np.abs(np.roll(m_v2, -1, axis=1) - m_v2), np.abs(np.roll(m_v2, 1, axis=1) - m_v2)) / 16.0
                dv2_y = np.maximum(np.abs(np.roll(m_v2, -1, axis=0) - m_v2), np.abs(np.roll(m_v2, 1, axis=0) - m_v2)) / 16.0
                max_dv2 = np.maximum(dv2_x, dv2_y)
                # Warm L1 activity adjacent to L2 super-block
                l1_active_warm = (state_l1 == 2) | (
                    (state_l1 == 1) & ((max_g1 > l1_split_ang) | (max_dv1 > l1_split_dv))
                )
                adj_l1_warm = (
                    l1_active_warm
                    | np.roll(l1_active_warm, 1, axis=0)
                    | np.roll(l1_active_warm, -1, axis=0)
                    | np.roll(l1_active_warm, 1, axis=1)
                    | np.roll(l1_active_warm, -1, axis=1)
                )
                l2_adj_warm = np.any(adj_l1_warm.reshape(n2, 4, n2, 4), axis=(1, 3))
                l2_elig = (state_l2 == 0) & ((step - last_switch_l2) >= min_dwell_steps)
                l2_to_split = l2_elig & (l2_adj_warm | (max_g2 > l1_split_ang) | (max_dv2 > l1_split_dv))

                # Enforce 2:1 balance cleanly WITH dwell check:
                # Only allow an L1 block to split to L0 if every neighboring L2 leaf is also eligible to split now!
                l2_will_be_leaf = (state_l2 == 0) & (~l2_elig)
                l2_blocked_on_l1 = np.repeat(np.repeat(l2_will_be_leaf, 4, axis=0), 4, axis=1)
                adj_blocked = (
                    np.roll(l2_blocked_on_l1, 1, axis=0)
                    | np.roll(l2_blocked_on_l1, -1, axis=0)
                    | np.roll(l2_blocked_on_l1, 1, axis=1)
                    | np.roll(l2_blocked_on_l1, -1, axis=1)
                )
                l1_to_split = cand_l1_split & (~adj_blocked)
                # Force any eligible L2 leaf adjacent to l1_to_split to split L2 -> L1 right now
                if np.any(l1_to_split):
                    nbr_s = (
                        np.roll(l1_to_split, 1, axis=0)
                        | np.roll(l1_to_split, -1, axis=0)
                        | np.roll(l1_to_split, 1, axis=1)
                        | np.roll(l1_to_split, -1, axis=1)
                    )
                    l2_to_split |= l2_elig & np.any(nbr_s.reshape(n2, 4, n2, 4), axis=(1, 3))
            else:
                l1_to_split = cand_l1_split

            # Candidate L0 -> L1 merges
            l0_to_merge = (state_l1 == 2) & calm_l0 & (~hold_l0) & ((step - last_switch_l1) >= min_dwell_steps)

            # Candidate L1 -> L2 merges (max_level == 2 only)
            l2_to_merge = np.zeros((n2, n2), dtype=bool)
            if max_level == 2:
                s1_after_l0 = state_l1.copy()
                s1_after_l0[l1_to_split] = 2
                s1_after_l0[l0_to_merge] = 1
                all_l1_leaves = np.all((s1_after_l0 == 1).reshape(n2, 4, n2, 4), axis=(1, 3))
                # 2:1 balance: cannot merge L2 if any 4-adjacent L1 cell outside this super-block is L0 (==2)
                ref_after = (s1_after_l0 == 2)
                nbr_ref_after = (
                    ref_after
                    | np.roll(ref_after, 1, axis=0)
                    | np.roll(ref_after, -1, axis=0)
                    | np.roll(ref_after, 1, axis=1)
                    | np.roll(ref_after, -1, axis=1)
                )
                l2_touches_l0 = np.any(nbr_ref_after.reshape(n2, 4, n2, 4), axis=(1, 3))
                # Internal calmness across the 16 L1 children
                t4 = m_th1.reshape(n2, 4, n2, 4)
                v4 = m_v1.reshape(n2, 4, n2, 4)
                disp2 = 1.0 - np.hypot(np.mean(np.cos(t4), axis=(1, 3)), np.mean(np.sin(t4), axis=(1, 3)))
                vstd2 = np.std(v4, axis=(1, 3))
                mg1_max2 = np.max(max_g1.reshape(n2, 4, n2, 4), axis=(1, 3))
                mdv1_max2 = np.max(max_dv1.reshape(n2, 4, n2, 4), axis=(1, 3))
                l1_dwell_ok = np.all(((step - last_switch_l1) >= min_dwell_steps).reshape(n2, 4, n2, 4), axis=(1, 3))
                l2_to_merge = (
                    (state_l2 == 1)
                    & all_l1_leaves
                    & (~l2_touches_l0)
                    & ((step - last_switch_l2) >= min_dwell_steps)
                    & l1_dwell_ok
                    & (disp2 < l1_merge_disp)
                    & (vstd2 < l1_merge_vstd)
                    & (mg1_max2 < l1_merge_ang)
                    & (mdv1_max2 < l1_merge_vstd)
                )

        any_change = False

        # --- STAGE A: Execute L2 -> L1 splits simultaneously & measure exact energy jump ---
        if np.any(l2_to_split):
            e_pot_b, e_kin_b = _tree_mechanical_energy()
            old_s2 = state_l2.copy()
            old_l2_snap = {k: list(v) for k, v in l2_leaves.items()}
            old_sm_a = dict(zip(arr["sm_keys"], arr["e_k"][arr["n_l0_in"] :].tolist()))
            n_batch_21 = 0
            coords_a = [(y2, x2) for y2 in range(n2) for x2 in range(n2) if l2_to_split[y2, x2]]
            if reverse_split_order:
                coords_a.reverse()
            for y2, x2 in coords_a:
                st_p = l2_leaves.pop((y2, x2))
                tc, vc, kxi_p, kyi_p, rxi_p, ryi_p = st_p
                (pl, pr, pu, pd), (wl, wr, wu, wd) = _get_l2_boundary_fields(
                    y2, x2, m_th1, m_v1, m_th2, m_v2, old_s2, old_l2_snap, old_sm_a, float(log_i0(kxi_p)), float(log_i0(kyi_p))
                )
                rx_in, ry_in, rx_l, rx_r, ry_u, ry_d = medium.patch_4x4_bond_r(y2 * 16, x2 * 16, 4)
                kx_in = _scale_child_k(kxi_p, rxi_p, rx_in)
                ky_in = _scale_child_k(kyi_p, ryi_p, ry_in)
                # Resolve existing finer width-4 perimeter seams directly; else scale pre-transition width-16 parent seam
                xf_l = (x2 * 16 - 1) % L
                xf_r = ((x2 + 1) * 16 - 1) % L
                yf_u = (y2 * 16 - 1) % L
                yf_d = ((y2 + 1) * 16 - 1) % L
                kx_l = _resolve_perimeter_k(old_sm_a, False, y2 * 16, xf_l, 4, 16, rx_l, kxi_p)
                kx_r = _resolve_perimeter_k(old_sm_a, False, y2 * 16, xf_r, 4, 16, rx_r, kxi_p)
                ky_u = _resolve_perimeter_k(old_sm_a, True, yf_u, x2 * 16, 4, 16, ry_u, kyi_p)
                ky_d = _resolve_perimeter_k(old_sm_a, True, yf_d, x2 * 16, 4, 16, ry_d, kyi_p)

                jx_in, jy_in = log_i0(kx_in), log_i0(ky_in)
                jx_l, jx_r, jy_u, jy_d = log_i0(kx_l), log_i0(kx_r), log_i0(ky_u), log_i0(ky_d)
                rig_th = np.full((4, 4), tc, dtype=np.float64)
                rig_v = np.full((4, 4), vc, dtype=np.float64)
                kir_th = weighted_kirchhoff_lift_4x4(tc, pl, pr, pu, pd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, True, use_weighted_th)
                kir_v = weighted_kirchhoff_lift_4x4(vc, wl, wr, wu, wd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, False, use_weighted_th)
                ch_th = kir_th if use_kirch_th else rig_th
                ch_v = kir_v if use_kirch_v else rig_v

                kkt_th_resids.append(weighted_kkt_residual_4x4(tc, ch_th, pl, pr, pu, pd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, True))
                kkt_v_resids.append(weighted_kkt_residual_4x4(vc, ch_v, wl, wr, wu, wd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, False))
                mom_lift_resids.append(abs(float(np.mean(ch_v)) - vc))

                state_l2[y2, x2] = 1
                dwell_times.append(int(step - last_switch_l2[y2, x2]))
                last_switch_l2[y2, x2] = step
                n_splits_l2_l1 += 1
                n_batch_21 += 1
                any_change = True
                if ever_l2[y2, x2]:
                    was_l2_then_l1[y2, x2] = True

                # Populate 16 L1 children & child inter-L1 seam bonds
                for dy in range(4):
                    y1_c = y2 * 4 + dy
                    if (False, y1_c * 4, xf_l, 4) not in seam_k_map:
                        seam_k_map[(False, y1_c * 4, xf_l, 4)] = float(kx_l[dy])
                    if (False, y1_c * 4, xf_r, 4) not in seam_k_map:
                        seam_k_map[(False, y1_c * 4, xf_r, 4)] = float(kx_r[dy])
                    for dx in range(4):
                        x1_c = x2 * 4 + dx
                        state_l1[y1_c, x1_c] = 1
                        last_switch_l1[y1_c, x1_c] = step
                        ever_l1_coarse[y1_c, x1_c] = True
                        rxi_c, ryi_c = medium.cell_interior_r(y1_c * 4, x1_c * 4, 4)
                        kxi_c = float(_scale_child_k(kxi_p, rxi_p, np.array([rxi_c]))[0])
                        kyi_c = float(_scale_child_k(kyi_p, ryi_p, np.array([ryi_c]))[0])
                        l1_leaves[(y1_c, x1_c)] = [float(ch_th[dy, dx]), float(ch_v[dy, dx]), kxi_c, kyi_c, rxi_c, ryi_c]
                        m_th1[y1_c, x1_c] = float(ch_th[dy, dx])
                        m_v1[y1_c, x1_c] = float(ch_v[dy, dx])
                        if dx < 3:
                            seam_k_map[(False, y1_c * 4, (x1_c + 1) * 4 - 1, 4)] = float(kx_in[dy, dx])
                        if dy < 3:
                            seam_k_map[(True, (y1_c + 1) * 4 - 1, x1_c * 4, 4)] = float(ky_in[dy, dx])
                for dx in range(4):
                    x1_c = x2 * 4 + dx
                    if (True, yf_u, x1_c * 4, 4) not in seam_k_map:
                        seam_k_map[(True, yf_u, x1_c * 4, 4)] = float(ky_u[dx])
                    if (True, yf_d, x1_c * 4, 4) not in seam_k_map:
                        seam_k_map[(True, yf_d, x1_c * 4, 4)] = float(ky_d[dx])
            _compile_sparse_arrays()
            e_pot_a, e_kin_a = _tree_mechanical_energy()
            split_pot_jumps_l2_l1.append((e_pot_a - e_pot_b) / float(n_batch_21))
            split_kin_jumps_l2_l1.append((e_kin_a - e_kin_b) / float(n_batch_21))

        # --- STAGE B: Execute L1 -> L0 splits simultaneously & measure exact energy jump + GT counterfactuals ---
        l1_split_all = l1_to_split | l1_to_split_from_new_l2
        if np.any(l1_split_all):
            e_pot_b, e_kin_b = _tree_mechanical_energy()
            old_s1 = state_l1.copy()
            old_l0_snap = {k: [v[0].copy(), v[1].copy()] for k, v in l0_blocks.items()}
            old_l1_snap = {k: list(v) for k, v in l1_leaves.items()}
            old_sm_b = dict(zip(arr["sm_keys"], arr["e_k"][arr["n_l0_in"] :].tolist()))
            n_batch_10 = 0
            coords_b = [(y1, x1) for y1 in range(n1) for x1 in range(n1) if l1_split_all[y1, x1]]
            if reverse_split_order:
                coords_b.reverse()
            for y1, x1 in coords_b:
                st_p = l1_leaves.pop((y1, x1))
                tc, vc, kxi_p, kyi_p, rxi_p, ryi_p = st_p
                (pl, pr, pu, pd), (wl, wr, wu, wd) = _get_l1_boundary_fields(
                    y1, x1, m_th1, m_v1, old_s1, old_l0_snap, old_l1_snap, old_sm_b, float(log_i0(kxi_p)), float(log_i0(kyi_p))
                )
                rx_in, ry_in, rx_l, rx_r, ry_u, ry_d = medium.patch_4x4_bond_r(y1 * 4, x1 * 4, 1)
                kx_in = _scale_child_k(kxi_p, rxi_p, rx_in)
                ky_in = _scale_child_k(kyi_p, ryi_p, ry_in)
                # Resolve existing finer width-1 perimeter seams directly; else scale pre-transition width-4 parent seam
                xf_l = (x1 * 4 - 1) % L
                xf_r = ((x1 + 1) * 4 - 1) % L
                yf_u = (y1 * 4 - 1) % L
                yf_d = ((y1 + 1) * 4 - 1) % L
                kx_l = _resolve_perimeter_k(old_sm_b, False, y1 * 4, xf_l, 1, 4, rx_l, kxi_p)
                kx_r = _resolve_perimeter_k(old_sm_b, False, y1 * 4, xf_r, 1, 4, rx_r, kxi_p)
                ky_u = _resolve_perimeter_k(old_sm_b, True, yf_u, x1 * 4, 1, 4, ry_u, kyi_p)
                ky_d = _resolve_perimeter_k(old_sm_b, True, yf_d, x1 * 4, 1, 4, ry_d, kyi_p)

                jx_in, jy_in = log_i0(kx_in), log_i0(ky_in)
                jx_l, jx_r, jy_u, jy_d = log_i0(kx_l), log_i0(kx_r), log_i0(ky_u), log_i0(ky_d)
                rig_th = np.full((4, 4), tc, dtype=np.float64)
                rig_v = np.full((4, 4), vc, dtype=np.float64)
                kir_w_th = weighted_kirchhoff_lift_4x4(tc, pl, pr, pu, pd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, True, True)
                kir_u_th = weighted_kirchhoff_lift_4x4(tc, pl, pr, pu, pd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, True, False)
                kir_v = weighted_kirchhoff_lift_4x4(vc, wl, wr, wu, wd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, False, use_weighted_th)
                ch_th = (kir_w_th if use_weighted_th else kir_u_th) if use_kirch_th else rig_th
                ch_v = kir_v if use_kirch_v else rig_v

                kkt_th_resids.append(weighted_kkt_residual_4x4(tc, ch_th, pl, pr, pu, pd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, True))
                kkt_v_resids.append(weighted_kkt_residual_4x4(vc, ch_v, wl, wr, wu, wd, jx_in, jy_in, jx_l, jx_r, jy_u, jy_d, False))
                mom_lift_resids.append(abs(float(np.mean(ch_v)) - vc))

                # Matched-event counterfactual comparison against fine GT at exact split moment (full 40-bond patch)!
                if gt_snapshots is not None and (step in gt_snapshots):
                    gt_th_s, gt_v_s = gt_snapshots[step]
                    ys_f = slice(y1 * 4, (y1 + 1) * 4)
                    xs_f = slice(x1 * 4, (x1 + 1) * 4)
                    gt_th_p = gt_th_s[ys_f, xs_f]
                    gt_v_p = gt_v_s[ys_f, xs_f]
                    gt_l = gt_th_s[ys_f, (x1 * 4 - 1) % L]
                    gt_r = gt_th_s[ys_f, ((x1 + 1) * 4) % L]
                    gt_u = gt_th_s[(y1 * 4 - 1) % L, xs_f]
                    gt_d = gt_th_s[((y1 + 1) * 4) % L, xs_f]
                    el_b = wrap_angle(pl - gt_l)
                    er_b = wrap_angle(pr - gt_r)
                    eu_b = wrap_angle(pu - gt_u)
                    ed_b = wrap_angle(pd - gt_d)

                    def _patch_th_e(p_th: np.ndarray) -> float:
                        eth = wrap_angle(p_th - gt_th_p)
                        return (
                            0.5 * float(np.sum(jx_in * (eth[:, 1:] - eth[:, :-1]) ** 2))
                            + 0.5 * float(np.sum(jy_in * (eth[1:, :] - eth[:-1, :]) ** 2))
                            + 0.5 * float(np.sum(jx_l * (eth[:, 0] - el_b) ** 2))
                            + 0.5 * float(np.sum(jx_r * (er_b - eth[:, -1]) ** 2))
                            + 0.5 * float(np.sum(jy_u * (eth[0, :] - eu_b) ** 2))
                            + 0.5 * float(np.sum(jy_d * (ed_b - eth[-1, :]) ** 2))
                        )

                    def _patch_e(p_th: np.ndarray, p_v: np.ndarray) -> float:
                        ev_p = p_v - gt_v_p
                        return 0.5 * mass * float(np.sum(ev_p * ev_p)) + _patch_th_e(p_th)

                    ew_s = _patch_e(kir_w_th, rig_v)
                    eu_s = _patch_e(kir_u_th, rig_v)
                    ef_s = _patch_e(kir_w_th, kir_v)
                    er_s = _patch_e(rig_th, rig_v)
                    split_cf_w_e.append(ew_s)
                    split_cf_u_e.append(eu_s)
                    split_cf_f_e.append(ef_s)
                    split_cf_r_e.append(er_s)
                    # Check if this 4x4 block truly straddles a heterogeneous refractive interface inside its interior!
                    j_in_min = min(float(np.min(jx_in)), float(np.min(jy_in)))
                    j_in_max = max(float(np.max(jx_in)), float(np.max(jy_in)))
                    if j_in_max > j_in_min * 1.10:
                        split_if_w_e.append(_patch_th_e(kir_w_th))
                        split_if_u_e.append(_patch_th_e(kir_u_th))
                        split_if_r_e.append(_patch_th_e(rig_th))

                state_l1[y1, x1] = 2
                dwell_times.append(int(step - last_switch_l1[y1, x1]))
                last_switch_l1[y1, x1] = step
                n_splits_l1_l0 += 1
                n_batch_10 += 1
                any_change = True
                if ever_l1_coarse[y1, x1]:
                    was_l1_then_l0[y1, x1] = True
                if was_l2_then_l1[y1 // 4, x1 // 4]:
                    was_l2_then_l0[y1 // 4, x1 // 4] = True

                l0_blocks[(y1, x1)] = [
                    ch_th.copy(),
                    ch_v.copy(),
                    kx_in,
                    ky_in,
                    None if medium.is_uniform else rx_in,
                    None if medium.is_uniform else ry_in,
                ]
                for iy in range(4):
                    if (False, y1 * 4 + iy, xf_l, 1) not in seam_k_map:
                        seam_k_map[(False, y1 * 4 + iy, xf_l, 1)] = float(kx_l[iy])
                    if (False, y1 * 4 + iy, xf_r, 1) not in seam_k_map:
                        seam_k_map[(False, y1 * 4 + iy, xf_r, 1)] = float(kx_r[iy])
                for ix in range(4):
                    if (True, yf_u, x1 * 4 + ix, 1) not in seam_k_map:
                        seam_k_map[(True, yf_u, x1 * 4 + ix, 1)] = float(ky_u[ix])
                    if (True, yf_d, x1 * 4 + ix, 1) not in seam_k_map:
                        seam_k_map[(True, yf_d, x1 * 4 + ix, 1)] = float(ky_d[ix])
            _compile_sparse_arrays()
            e_pot_a, e_kin_a = _tree_mechanical_energy()
            split_pot_jumps_l1_l0.append((e_pot_a - e_pot_b) / float(n_batch_10))
            split_kin_jumps_l1_l0.append((e_kin_a - e_kin_b) / float(n_batch_10))

        # --- STAGE C: Execute L0 -> L1 merges ---
        if np.any(l0_to_merge):
            for y1 in range(n1):
                for x1 in range(n1):
                    if not l0_to_merge[y1, x1]:
                        continue
                    blk = l0_blocks.pop((y1, x1))
                    tc = float(math.atan2(float(np.mean(np.sin(blk[0]))), float(np.mean(np.cos(blk[0])))))
                    vc = float(np.mean(blk[1]))
                    kxi = float(np.mean(blk[2]))
                    kyi = float(np.mean(blk[3]))
                    rxi, ryi = medium.cell_interior_r(y1 * 4, x1 * 4, 4)
                    l1_leaves[(y1, x1)] = [tc, vc, kxi, kyi, rxi, ryi]
                    state_l1[y1, x1] = 1
                    ever_l1_coarse[y1, x1] = True
                    dwell_times.append(int(step - last_switch_l1[y1, x1]))
                    last_switch_l1[y1, x1] = step
                    n_merges_l0_l1 += 1
                    any_change = True
                    if was_l1_then_l0[y1, x1]:
                        completed_cfc_l1[y1, x1] = True
                    # Average perimeter 1-site seam faces into 4-site L1 seam faces
                    xf_l = (x1 * 4 - 1) % L
                    xf_r = ((x1 + 1) * 4 - 1) % L
                    yf_u = (y1 * 4 - 1) % L
                    yf_d = ((y1 + 1) * 4 - 1) % L
                    seam_k_map[(False, y1 * 4, xf_l, 4)] = float(np.mean([seam_k_map.get((False, y1 * 4 + iy, xf_l, 1), kxi) for iy in range(4)]))
                    seam_k_map[(False, y1 * 4, xf_r, 4)] = float(np.mean([seam_k_map.get((False, y1 * 4 + iy, xf_r, 1), kxi) for iy in range(4)]))
                    seam_k_map[(True, yf_u, x1 * 4, 4)] = float(np.mean([seam_k_map.get((True, yf_u, x1 * 4 + ix, 1), kyi) for ix in range(4)]))
                    seam_k_map[(True, yf_d, x1 * 4, 4)] = float(np.mean([seam_k_map.get((True, yf_d, x1 * 4 + ix, 1), kyi) for ix in range(4)]))

        # --- STAGE D: Execute L1 -> L2 super-block merges ---
        if np.any(l2_to_merge):
            for y2 in range(n2):
                for x2 in range(n2):
                    if not l2_to_merge[y2, x2]:
                        continue
                    ths_c, vs_c = [], []
                    sum_int_x, sum_int_y = 0.0, 0.0
                    sum_sm_x, sum_sm_y = 0.0, 0.0
                    for dy in range(4):
                        for dx in range(4):
                            y1_c, x1_c = y2 * 4 + dy, x2 * 4 + dx
                            st_c = l1_leaves.pop((y1_c, x1_c))
                            ths_c.append(st_c[0])
                            vs_c.append(st_c[1])
                            sum_int_x += st_c[2]
                            sum_int_y += st_c[3]
                            state_l1[y1_c, x1_c] = 0
                            if dx < 3:
                                sum_sm_x += seam_k_map.get((False, y1_c * 4, (x1_c + 1) * 4 - 1, 4), st_c[2])
                            if dy < 3:
                                sum_sm_y += seam_k_map.get((True, (y1_c + 1) * 4 - 1, x1_c * 4, 4), st_c[3])
                    ths_arr = np.array(ths_c, dtype=np.float64)
                    tc = float(math.atan2(float(np.mean(np.sin(ths_arr))), float(np.mean(np.cos(ths_arr)))))
                    vc = float(np.mean(vs_c))
                    # Exact fine-bond-count arithmetic average over 240 interior bonds (16*12 interior + 12*4 seam)
                    kxi = (12.0 * sum_int_x + 4.0 * sum_sm_x) / 240.0
                    kyi = (12.0 * sum_int_y + 4.0 * sum_sm_y) / 240.0
                    rxi, ryi = medium.cell_interior_r(y2 * 16, x2 * 16, 16)
                    l2_leaves[(y2, x2)] = [tc, vc, kxi, kyi, rxi, ryi]
                    state_l2[y2, x2] = 0
                    ever_l2[y2, x2] = True
                    dwell_times.append(int(step - last_switch_l2[y2, x2]))
                    last_switch_l2[y2, x2] = step
                    n_merges_l1_l2 += 1
                    any_change = True
                    if was_l2_then_l1[y2, x2]:
                        completed_cfc_l2[y2, x2] = True
                    if was_l2_then_l0[y2, x2]:
                        completed_full_rec[y2, x2] = True
                    xf_l = (x2 * 16 - 1) % L
                    xf_r = ((x2 + 1) * 16 - 1) % L
                    yf_u = (y2 * 16 - 1) % L
                    yf_d = ((y2 + 1) * 16 - 1) % L
                    seam_k_map[(False, y2 * 16, xf_l, 16)] = float(np.mean([seam_k_map.get((False, (y2 * 4 + dy) * 4, xf_l, 4), kxi) for dy in range(4)]))
                    seam_k_map[(False, y2 * 16, xf_r, 16)] = float(np.mean([seam_k_map.get((False, (y2 * 4 + dy) * 4, xf_r, 4), kxi) for dy in range(4)]))
                    seam_k_map[(True, yf_u, x2 * 16, 16)] = float(np.mean([seam_k_map.get((True, yf_u, (x2 * 4 + dx) * 4, 4), kyi) for dx in range(4)]))
                    seam_k_map[(True, yf_d, x2 * 16, 16)] = float(np.mean([seam_k_map.get((True, yf_d, (x2 * 4 + dx) * 4, 4), kyi) for dx in range(4)]))

        if record_tree_trace:
            tree_trace[step] = (state_l2.copy(), state_l1.copy())

        if any_change:
            ok_inv, _, _, _ = verify_tree_invariants(state_l2, state_l1, L)
            if not ok_inv:
                all_invariants_ok = False
            _compile_sparse_arrays()
            f_cur = _compute_forces(arr["th"], arr["kix"], arr["kiy"], arr["e_k"])
        _release_l0_staging_arrays()

    # 3. Main Sparse Time-Stepping Loop (zero lingering init/step/transition temporaries in frame!)
    for step in range(n_steps):
        _step_sparse_once()
        active_dof_trace.append(float(arr["th"].size) / float(L * L))
        state_bytes_trace.append(_current_state_bytes())
        if adaptive_mode and ((step + 1) % split_interval == 0):
            _run_transition_step(step)

    # 4. Exact Post-Transition Terminal Projection (ZERO stale bonds / stale DOF after final-step merges!)
    ok_final, cnt_l0_f, cnt_l1_f, cnt_l2_f = verify_tree_invariants(state_l2, state_l1, L)
    if not ok_final:
        all_invariants_ok = False
    final_active_dof = float(arr["th"].size) / float(L * L)
    final_state_bytes = _current_state_bytes()
    _sync_arrays_back_to_dicts()

    th_out = np.empty((L, L), dtype=np.float64)
    v_out = np.empty((L, L), dtype=np.float64)
    kx_out = np.empty((L, L), dtype=np.float64)
    ky_out = np.empty((L, L), dtype=np.float64)
    for (y2, x2), st in l2_leaves.items():
        ys = slice(y2 * 16, (y2 + 1) * 16)
        xs = slice(x2 * 16, (x2 + 1) * 16)
        th_out[ys, xs] = st[0]
        v_out[ys, xs] = st[1]
        kx_out[ys, xs] = st[2]
        ky_out[ys, xs] = st[3]
    for (y1, x1), st in l1_leaves.items():
        ys = slice(y1 * 4, (y1 + 1) * 4)
        xs = slice(x1 * 4, (x1 + 1) * 4)
        th_out[ys, xs] = st[0]
        v_out[ys, xs] = st[1]
        kx_out[ys, xs] = st[2]
        ky_out[ys, xs] = st[3]
    for (y1, x1), blk in l0_blocks.items():
        ys = slice(y1 * 4, (y1 + 1) * 4)
        xs = slice(x1 * 4, (x1 + 1) * 4)
        th_out[ys, xs] = blk[0]
        v_out[ys, xs] = blk[1]
        kx_out[ys, x1 * 4 : (x1 + 1) * 4 - 1] = blk[2]
        ky_out[y1 * 4 : (y1 + 1) * 4 - 1, xs] = blk[3]
    # Project exact post-transition seam bonds onto every inter-block seam face
    for (is_y, yf, xf, w), kv in seam_k_map.items():
        if not is_y:
            kx_out[yf : yf + w, xf] = kv
        else:
            ky_out[yf, xf : xf + w] = kv

    return {
        "th": th_out,
        "v": v_out,
        "kx": kx_out,
        "ky": ky_out,
        "state_l2": state_l2,
        "state_l1": state_l1,
        "tree_trace": tree_trace,
        "invariants_ok": bool(all_invariants_ok),
        "n_splits_l2_l1": int(n_splits_l2_l1),
        "n_splits_l1_l0": int(n_splits_l1_l0),
        "n_merges_l0_l1": int(n_merges_l0_l1),
        "n_merges_l1_l2": int(n_merges_l1_l2),
        "cfc_l2_blocks": int(np.sum(completed_cfc_l2)),
        "cfc_l1_blocks": int(np.sum(completed_cfc_l1)),
        "deep_l2_to_l0_blocks": int(np.sum(was_l2_then_l0)),
        "full_recursive_cycles": int(np.sum(completed_full_rec)),
        "min_dwell": int(min(dwell_times)) if dwell_times else int(n_steps),
        "mean_active_dof": float(np.mean(active_dof_trace)),
        "peak_active_dof": float(np.max(active_dof_trace)),
        "final_active_dof": float(final_active_dof),
        "mean_state_bytes": float(np.mean(state_bytes_trace)),
        "peak_state_bytes": int(max(state_bytes_trace)),
        "final_state_bytes": int(final_state_bytes),
        "bond_evals": int(total_bond_evals),
        "final_counts": {"l0": cnt_l0_f, "l1": cnt_l1_f, "l2": cnt_l2_f},
        "max_kkt_th": float(max(kkt_th_resids)) if kkt_th_resids else 0.0,
        "max_kkt_v": float(max(kkt_v_resids)) if kkt_v_resids else 0.0,
        "max_mom_lift": float(max(mom_lift_resids)) if mom_lift_resids else 0.0,
        "max_split_kin_jump_l2_l1": float(max(abs(x) for x in split_kin_jumps_l2_l1)) if split_kin_jumps_l2_l1 else 0.0,
        "mean_split_kin_jump_l2_l1": float(np.mean(split_kin_jumps_l2_l1)) if split_kin_jumps_l2_l1 else 0.0,
        "mean_split_pot_jump_l2_l1": float(np.mean(split_pot_jumps_l2_l1)) if split_pot_jumps_l2_l1 else 0.0,
        "max_split_kin_jump_l1_l0": float(max(abs(x) for x in split_kin_jumps_l1_l0)) if split_kin_jumps_l1_l0 else 0.0,
        "mean_split_kin_jump_l1_l0": float(np.mean(split_kin_jumps_l1_l0)) if split_kin_jumps_l1_l0 else 0.0,
        "mean_split_pot_jump_l1_l0": float(np.mean(split_pot_jumps_l1_l0)) if split_pot_jumps_l1_l0 else 0.0,
        "split_cf_w_e": float(np.mean(split_cf_w_e)) if split_cf_w_e else 0.0,
        "split_cf_u_e": float(np.mean(split_cf_u_e)) if split_cf_u_e else 0.0,
        "split_cf_f_e": float(np.mean(split_cf_f_e)) if split_cf_f_e else 0.0,
        "split_cf_r_e": float(np.mean(split_cf_r_e)) if split_cf_r_e else 0.0,
        "n_if_splits": int(len(split_if_w_e)),
        "split_if_w_e": float(np.mean(split_if_w_e)) if split_if_w_e else 0.0,
        "split_if_u_e": float(np.mean(split_if_u_e)) if split_if_u_e else 0.0,
        "split_if_r_e": float(np.mean(split_if_r_e)) if split_if_r_e else 0.0,
    }


# ---------------------------------------------------------------------------
# 6. Error-Energy Proxies & World Runners (Gates 2, 3, and 4)
# ---------------------------------------------------------------------------


def _estimate_packet_center(th: np.ndarray, v: np.ndarray, j_ref: float, mass: float) -> Tuple[float, float]:
    L = th.shape[0]
    dx = wrap_angle(np.roll(th, -1, axis=1) - th)
    dy = wrap_angle(np.roll(th, -1, axis=0) - th)
    edens = 0.5 * mass * v * v + 0.5 * j_ref * (dx * dx + dy * dy)
    yy, xx = np.indices((L, L), dtype=np.float64)
    ang_x = 2.0 * math.pi * xx / float(L)
    ang_y = 2.0 * math.pi * yy / float(L)
    cx = (math.atan2(float(np.sum(edens * np.sin(ang_x))), float(np.sum(edens * np.cos(ang_x)))) % (2.0 * math.pi)) * (L / (2.0 * math.pi))
    cy = (math.atan2(float(np.sum(edens * np.sin(ang_y))), float(np.sum(edens * np.cos(ang_y)))) % (2.0 * math.pi)) * (L / (2.0 * math.pi))
    return float(cy), float(cx)


def _torus_dist(p0: Tuple[float, float], p1: Tuple[float, float], side_l: int) -> float:
    dy = ((p1[0] - p0[0] + 0.5 * side_l) % side_l) - 0.5 * side_l
    dx = ((p1[1] - p0[1] + 0.5 * side_l) % side_l) - 0.5 * side_l
    return float(math.hypot(dx, dy))


def _evaluate_against_gt(
    sim: Dict[str, Any],
    gt: Dict[str, Any],
    j_ref_fft: float,
    mass: float,
    far_mask: np.ndarray,
    kx0: Optional[np.ndarray] = None,
    ky0: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Quadratic mechanical error-energy proxies (E_rad, E_highk, E_far) + phase/velocity/bond RMS."""
    L = int(gt["th"].shape[0])
    eth = wrap_angle(sim["th"] - gt["th"])
    ev = sim["v"] - gt["v"]
    jx_gt = log_i0(gt["kx"])
    jy_gt = log_i0(gt["ky"])
    e_kin_site = 0.5 * mass * ev * ev
    e_pot_site = 0.5 * (jx_gt * (np.roll(eth, -1, axis=1) - eth) ** 2 + jy_gt * (np.roll(eth, -1, axis=0) - eth) ** 2)
    e_rad = float(np.sum(e_kin_site + e_pot_site))
    e_far = float(np.sum(np.where(far_mask, e_kin_site + e_pot_site, 0.0)))

    # High-wavenumber sub-L1 band: max(|kx|, |ky|) > pi / 4
    qx = 2.0 * math.pi * np.fft.fftfreq(L)[None, :]
    qy = 2.0 * math.pi * np.fft.fftfreq(L)[:, None]
    hk_mask = np.maximum(np.abs(qx), np.abs(qy)) > (math.pi / 4.0)
    eth_hat = np.fft.fft2(eth)
    ev_hat = np.fft.fft2(ev)
    disp_k = 4.0 * np.sin(0.5 * qx) ** 2 + 4.0 * np.sin(0.5 * qy) ** 2
    spec_e = (0.5 * mass * (np.abs(ev_hat) ** 2) + 0.5 * j_ref_fft * disp_k * (np.abs(eth_hat) ** 2)) / float(L * L)
    e_highk = float(np.sum(spec_e[hk_mask]))

    th_rms = float(np.sqrt(np.mean(eth * eth)))
    v_rms = float(np.sqrt(np.mean(ev * ev)))
    k_rms = float(np.sqrt(0.5 * (np.mean((sim["kx"] - gt["kx"]) ** 2) + np.mean((sim["ky"] - gt["ky"]) ** 2))))
    # Active-wave-zone bond RMS: strictly GT-defined wave-energy core (identical mask across all modes!)
    edens_gt = 0.5 * mass * (gt["v"] ** 2) + 0.5 * (
        jx_gt * wrap_angle(np.roll(gt["th"], -1, axis=1) - gt["th"]) ** 2
        + jy_gt * wrap_angle(np.roll(gt["th"], -1, axis=0) - gt["th"]) ** 2
    )
    act_mask = edens_gt >= 0.05 * float(np.max(edens_gt))
    if np.any(act_mask):
        k_act_rms = float(np.sqrt(0.5 * (np.mean((sim["kx"][act_mask] - gt["kx"][act_mask]) ** 2) + np.mean((sim["ky"][act_mask] - gt["ky"][act_mask]) ** 2))))
    else:
        k_act_rms = k_rms
    return {
        "e_rad": e_rad,
        "e_highk": e_highk,
        "e_far": e_far,
        "th_rms": th_rms,
        "v_rms": v_rms,
        "k_rms": k_rms,
        "k_act_rms": k_act_rms,
    }


def _pack_mode_metrics(out: Dict[str, Any], ev: Dict[str, float], gt_bytes: int, gt_evals: int) -> Dict[str, Any]:
    return {
        **ev,
        "invariants_ok": out["invariants_ok"],
        "n_splits_l2_l1": out["n_splits_l2_l1"],
        "n_splits_l1_l0": out["n_splits_l1_l0"],
        "n_merges_l0_l1": out["n_merges_l0_l1"],
        "n_merges_l1_l2": out["n_merges_l1_l2"],
        "cfc_l2_blocks": out["cfc_l2_blocks"],
        "cfc_l1_blocks": out["cfc_l1_blocks"],
        "deep_l2_to_l0_blocks": out["deep_l2_to_l0_blocks"],
        "full_recursive_cycles": out["full_recursive_cycles"],
        "min_dwell": out["min_dwell"],
        "mean_active_dof": out["mean_active_dof"],
        "peak_active_dof": out["peak_active_dof"],
        "final_active_dof": out["final_active_dof"],
        "mean_state_bytes": out["mean_state_bytes"],
        "peak_state_bytes": out["peak_state_bytes"],
        "final_state_bytes": out["final_state_bytes"],
        "memory_compression_ratio": float(gt_bytes) / max(out["mean_state_bytes"], 1.0),
        "bond_evals": out["bond_evals"],
        "work_reduction_ratio": float(gt_evals) / max(float(out["bond_evals"]), 1.0),
        "max_kkt_th": out["max_kkt_th"],
        "max_kkt_v": out["max_kkt_v"],
        "max_mom_lift": out["max_mom_lift"],
        "max_split_kin_jump_l2_l1": out["max_split_kin_jump_l2_l1"],
        "mean_split_kin_jump_l2_l1": out["mean_split_kin_jump_l2_l1"],
        "mean_split_pot_jump_l2_l1": out["mean_split_pot_jump_l2_l1"],
        "max_split_kin_jump_l1_l0": out["max_split_kin_jump_l1_l0"],
        "mean_split_kin_jump_l1_l0": out["mean_split_kin_jump_l1_l0"],
        "mean_split_pot_jump_l1_l0": out["mean_split_pot_jump_l1_l0"],
        "split_cf_w_e": out["split_cf_w_e"],
        "split_cf_u_e": out["split_cf_u_e"],
        "split_cf_f_e": out["split_cf_f_e"],
        "split_cf_r_e": out["split_cf_r_e"],
        "n_if_splits": out["n_if_splits"],
        "split_if_w_e": out["split_if_w_e"],
        "split_if_u_e": out["split_if_u_e"],
        "split_if_r_e": out["split_if_r_e"],
    }


def _far_mask(side_l: int, cy: float, cx: float, radius: float) -> np.ndarray:
    yy, xx = np.indices((side_l, side_l), dtype=np.float64)
    dy = ((yy - cy + 0.5 * side_l) % side_l) - 0.5 * side_l
    dx = ((xx - cx + 0.5 * side_l) % side_l) - 0.5 * side_l
    return (dx * dx + dy * dy) >= (radius * radius)


def run_gate2_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Gate 2: 128x128 3-level recursive wave handoff, 2-stage kinetic-injection paradox & 3lvl vs 2lvl."""
    L = int(world["side_l"])
    mass = float(world["mass"])
    gamma = float(world["gamma"])
    eta_k = float(world["eta_k"])
    dt = float(world["dt"])
    n_steps = int(world["n_steps"])
    medium = medium_from_world(world)
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)

    th0, v0 = init_wave_packet_unidirectional(
        L, world["x0"], world["y0"], world["amp"], world["sigma_x"], world["sigma_y"],
        world["kx0"], world["ky0"], medium.j_eq_fast, mass
    )
    kx0, ky0 = init_living_bonds_fine(rng, th0, medium, float(world["k_pert"]))

    gt = run_fine_gt_2d(th0, v0, kx0, ky0, medium, mass, gamma, eta_k, dt, n_steps, record_snapshots=True)
    c0 = _estimate_packet_center(th0, v0, medium.j_eq_fast, mass)
    c1 = _estimate_packet_center(gt["th"], gt["v"], medium.j_eq_fast, mass)
    travel = _torus_dist(c0, c1, L)
    fmask = _far_mask(L, c1[0], c1[1], 14.0)

    modes = (
        "kirchhoff_3lvl_kn",
        "kirchhoff_3lvl_full",
        "kirchhoff_3lvl_full_mm",
        "rigid_3lvl_free",
        "rigid_3lvl_mm",
        "kirchhoff_2lvl_kn",
        "frozen_k_3lvl",
        "uniform_l2",
    )
    m_res: Dict[str, Any] = {}
    kn_trace: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None
    arrays: Dict[str, np.ndarray] = {}
    for mname in modes:
        f_tr = kn_trace if mname in ("kirchhoff_3lvl_full_mm", "rigid_3lvl_mm") else None
        snaps = gt["snapshots"] if mname == "kirchhoff_3lvl_kn" else None
        out = run_sparse_3level_living(
            th0, v0, kx0, ky0, medium, mass, gamma, eta_k, dt, n_steps, mname,
            record_tree_trace=(mname == "kirchhoff_3lvl_kn"),
            forced_tree_trace=f_tr,
            gt_snapshots=snaps,
        )
        if mname == "kirchhoff_3lvl_kn":
            kn_trace = out["tree_trace"]
        ev = _evaluate_against_gt(out, gt, medium.j_eq_fast, mass, fmask)
        m_res[mname] = _pack_mode_metrics(out, ev, gt["state_bytes"], gt["bond_evals"])
        if mname in ("kirchhoff_3lvl_kn", "rigid_3lvl_mm"):
            # Store 2x-downsampled 64x64 diagnostic snapshots to keep archive compact while exact
            arrays[f"{world['world_id']}_{mname}_th_ds2"] = out["th"][::2, ::2].copy()
    arrays[f"{world['world_id']}_gt_th_ds2"] = gt["th"][::2, ::2].copy()

    rec = {
        "world_id": world["world_id"],
        "gate": "gate2_recursive_3lvl",
        "seed": int(world["seed"]),
        "side_l": L,
        "gt_travel": float(travel),
        "gt_state_bytes": int(gt["state_bytes"]),
        "gt_bond_evals": int(gt["bond_evals"]),
        "modes": m_res,
    }
    return rec, arrays


def run_gate3_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Gate 3: 128x128 heterogeneous living wave refraction (slab & lens) + weighted vs unweighted Kirchhoff."""
    L = int(world["side_l"])
    mass = float(world["mass"])
    gamma = float(world["gamma"])
    eta_k = float(world["eta_k"])
    dt = float(world["dt"])
    n_steps = int(world["n_steps"])
    medium = medium_from_world(world)
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)

    th0, v0 = init_wave_packet_unidirectional(
        L, world["x0"], world["y0"], world["amp"], world["sigma_x"], world["sigma_y"],
        world["kx0"], world["ky0"], medium.j_eq_fast, mass
    )
    kx0, ky0 = init_living_bonds_fine(rng, th0, medium, float(world["k_pert"]))

    gt = run_fine_gt_2d(th0, v0, kx0, ky0, medium, mass, gamma, eta_k, dt, n_steps, record_snapshots=True)
    j_avg = 0.5 * (medium.j_eq_fast + medium.j_eq_slow)
    c0 = _estimate_packet_center(th0, v0, medium.j_eq_fast, mass)
    c1 = _estimate_packet_center(gt["th"], gt["v"], j_avg, mass)
    travel = _torus_dist(c0, c1, L)
    fmask = _far_mask(L, c1[0], c1[1], 16.0)

    # Measure two-sided slow-region transmission & residual fast-region energy occupancy in fine GT
    jx_gt, jy_gt = log_i0(gt["kx"]), log_i0(gt["ky"])
    edens_gt = 0.5 * mass * gt["v"] ** 2 + 0.5 * (
        jx_gt * wrap_angle(np.roll(gt["th"], -1, axis=1) - gt["th"]) ** 2
        + jy_gt * wrap_angle(np.roll(gt["th"], -1, axis=0) - gt["th"]) ** 2
    )
    tot_e = max(float(np.sum(edens_gt)), 1e-12)
    yy, xx = np.indices((L, L), dtype=np.float64)
    if str(world["subtype"]) == "oblique_slab":
        slow_region = (xx >= int(world["interface_x"]))
    else:
        dx = ((xx - float(world["lens_cx"]) + 0.5 * L) % L) - 0.5 * L
        dy = ((yy - float(world["lens_cy"]) + 0.5 * L) % L) - 0.5 * L
        slow_region = (dx * dx + dy * dy) <= float(world["lens_r"]) ** 2
    slow_energy_frac = float(np.sum(edens_gt[slow_region])) / tot_e
    fast_energy_frac = 1.0 - slow_energy_frac

    modes = (
        "weighted_kirchhoff_kn",
        "unweighted_kirchhoff_kn",
        "unweighted_kirchhoff_mm",
        "rigid_3lvl_mm",
        "frozen_k_3lvl",
        "static_init_mask",
    )
    m_res: Dict[str, Any] = {}
    kn_trace: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None
    arrays: Dict[str, np.ndarray] = {}
    for mname in modes:
        f_tr = kn_trace if mname in ("unweighted_kirchhoff_mm", "rigid_3lvl_mm") else None
        snaps = gt["snapshots"] if mname == "weighted_kirchhoff_kn" else None
        out = run_sparse_3level_living(
            th0, v0, kx0, ky0, medium, mass, gamma, eta_k, dt, n_steps, mname,
            record_tree_trace=(mname == "weighted_kirchhoff_kn"),
            forced_tree_trace=f_tr,
            gt_snapshots=snaps,
        )
        if mname == "weighted_kirchhoff_kn":
            kn_trace = out["tree_trace"]
        ev = _evaluate_against_gt(out, gt, j_avg, mass, fmask)
        m_res[mname] = _pack_mode_metrics(out, ev, gt["state_bytes"], gt["bond_evals"])
        if mname in ("weighted_kirchhoff_kn", "rigid_3lvl_mm"):
            arrays[f"{world['world_id']}_{mname}_th_ds2"] = out["th"][::2, ::2].copy()
    arrays[f"{world['world_id']}_gt_th_ds2"] = gt["th"][::2, ::2].copy()

    rec = {
        "world_id": world["world_id"],
        "gate": "gate3_heterogeneous_media",
        "subtype": str(world["subtype"]),
        "seed": int(world["seed"]),
        "side_l": L,
        "gt_travel": float(travel),
        "slow_energy_frac": float(slow_energy_frac),
        "fast_energy_frac": float(fast_energy_frac),
        "gt_state_bytes": int(gt["state_bytes"]),
        "gt_bond_evals": int(gt["bond_evals"]),
        "modes": m_res,
    }
    return rec, arrays


def run_gate4_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Gate 4: Large 256x256 (65,536-site) 3-level scaling, exact memory bytes & bond-eval reduction."""
    L = int(world["side_l"])
    mass = float(world["mass"])
    gamma = float(world["gamma"])
    eta_k = float(world["eta_k"])
    dt = float(world["dt"])
    n_steps = int(world["n_steps"])
    medium = medium_from_world(world)
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)

    th0, v0 = init_wave_packet_unidirectional(
        L, world["x0"], world["y0"], world["amp"], world["sigma_x"], world["sigma_y"],
        world["kx0"], world["ky0"], medium.j_eq_fast, mass
    )
    kx0, ky0 = init_living_bonds_fine(rng, th0, medium, float(world["k_pert"]))

    gt = run_fine_gt_2d(th0, v0, kx0, ky0, medium, mass, gamma, eta_k, dt, n_steps, record_snapshots=False)
    j_avg = 0.5 * (medium.j_eq_fast + medium.j_eq_slow)
    c0 = _estimate_packet_center(th0, v0, medium.j_eq_fast, mass)
    c1 = _estimate_packet_center(gt["th"], gt["v"], j_avg, mass)
    travel = _torus_dist(c0, c1, L)
    fmask = _far_mask(L, c1[0], c1[1], 18.0)

    modes = (
        "kirchhoff_3lvl_kn",
        "kirchhoff_3lvl_full_mm",
        "rigid_3lvl_mm",
        "kirchhoff_2lvl_kn",
        "uniform_l2",
    )
    m_res: Dict[str, Any] = {}
    kn_trace: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None
    arrays: Dict[str, np.ndarray] = {}
    for mname in modes:
        f_tr = kn_trace if mname in ("kirchhoff_3lvl_full_mm", "rigid_3lvl_mm") else None
        out = run_sparse_3level_living(
            th0, v0, kx0, ky0, medium, mass, gamma, eta_k, dt, n_steps, mname,
            record_tree_trace=(mname == "kirchhoff_3lvl_kn"),
            forced_tree_trace=f_tr,
            gt_snapshots=None,
        )
        if mname == "kirchhoff_3lvl_kn":
            kn_trace = out["tree_trace"]
        ev = _evaluate_against_gt(out, gt, j_avg, mass, fmask)
        m_res[mname] = _pack_mode_metrics(out, ev, gt["state_bytes"], gt["bond_evals"])
        if mname == "kirchhoff_3lvl_kn":
            arrays[f"{world['world_id']}_kn_th_ds4"] = out["th"][::4, ::4].copy()
    arrays[f"{world['world_id']}_gt_th_ds4"] = gt["th"][::4, ::4].copy()

    rec = {
        "world_id": world["world_id"],
        "gate": "gate4_scale_and_speedup",
        "subtype": str(world["subtype"]),
        "seed": int(world["seed"]),
        "side_l": L,
        "gt_travel": float(travel),
        "gt_state_bytes": int(gt["state_bytes"]),
        "gt_bond_evals": int(gt["bond_evals"]),
        "modes": m_res,
    }
    return rec, arrays
