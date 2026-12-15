"""M3D-03. Replay diagnostic U(1) CliffordCLR on the six saved LP096 paths."""

import json
from pathlib import Path

import numpy as np
from scipy.special import i0e, i1e

from .adapter import require


CHANNELS = ("break", "form")
TAUS = (500, 100, 20)
SUBSTEPS = 80
NUC_SEED = 0.02


def _rate(k, c):
    # LP096 uses r = 6, eta = 1. The common Bessel scaling cancels.
    return c * (i1e(k) / i0e(k)) - (2.0 / 6.0) * k


def integrate(s, c, k0, tau):
    """Integrate both bonds in traversal order, with linear c over each segment."""
    s, c, k0 = (np.asarray(a, dtype=float) for a in (s, c, k0))
    require(s.ndim == 1 and s.size and c.shape == (s.size, 2) and k0.shape == (2,)
            and all(np.isfinite(a).all() for a in (s, c, k0, tau)) and tau >= 0,
            "Invalid CLR inputs")
    out = np.empty_like(c)
    out[0] = k0
    for i, ds in enumerate(np.diff(s)):
        k = out[i]
        dt = tau * abs(ds) / SUBSTEPS
        dc = (c[i + 1] - c[i]) / SUBSTEPS
        if dt == 0:
            out[i + 1] = k
            continue
        for j in range(SUBSTEPS):
            a = c[i] + j * dc
            mid, b = a + 0.5 * dc, a + dc
            # External LP096 nucleation rule, applied separately to each bond.
            above = (a > 2/3) | (mid > 2/3) | (b > 2/3)
            k = np.where(above & (k < NUC_SEED), NUC_SEED, k)
            k1 = _rate(k, a)
            k2 = _rate(np.maximum(0, k + 0.5 * dt * k1), mid)
            k3 = _rate(np.maximum(0, k + 0.5 * dt * k2), mid)
            k4 = _rate(np.maximum(0, k + dt * k3), b)
            k = np.maximum(0, k + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4))
        out[i + 1] = k
    require(np.isfinite(out).all(), "Nonfinite CLR trajectory")
    return out


def _extract(rid, irc):
    images = irc["images"]
    n = len(images)
    s = np.array([p["s_mw"] for p in images], dtype=float)
    energy = np.array([p["E"] for p in images], dtype=float)
    static = np.array([[[p[f"r_{ch}"], p[ch]["c_AB"], p[ch]["BW"], p[ch]["K_star"]]
                        for ch in CHANNELS] for p in images], dtype=float)
    saved = np.array([[p[f"K_{ch}_living"] for ch in CHANNELS] for p in images], dtype=float)
    require(n == irc["n_images"] and n >= 3 and s.shape == energy.shape == (n,)
            and static.shape == (n, 2, 4) and saved.shape == (n, 2)
            and all(np.isfinite(a).all() for a in (s, energy, static, saved))
            and np.all(np.diff(s) > 0), f"Invalid LP096 path {rid}")

    c, star = static[:, :, 1], static[:, :, 3]
    saved_area = irc["ts_localization"]["living_hysteresis_area_by_tau"]
    couplings, areas, errors = {}, {}, {}
    for tau in TAUS:
        key = str(tau)
        forward = integrate(s, c, star[0], tau)
        # Start anew at the opposite endpoint, then restore archive geometry order.
        reverse = integrate(s[::-1], c[::-1], star[-1], tau)[::-1]
        couplings[key] = [forward.tolist(), reverse.tolist()]
        areas[key] = float(np.trapezoid(np.abs(forward - reverse).sum(axis=1), s))
        errors[key] = abs(areas[key] - saved_area[f"tau_{tau}"])
        require(errors[key] < 1e-8, f"LP096 hysteresis mismatch {rid} tau={tau}")

    channel_error = np.max(np.abs(saved - couplings["500"][0]), axis=0)
    require(channel_error.max() < 1e-9, f"LP096 forward mismatch {rid}")
    parity = dict(forward_max_abs=float(channel_error.max()),
                  forward_max_abs_by_channel=dict(zip(CHANNELS, channel_error.tolist())),
                  hysteresis_area=areas, hysteresis_abs_error=errors)
    return dict(id=rid, family="substitution" if rid in ("R3", "R6") else rid,
                scope=irc["pathway_scope"], s=s.tolist(), energy=energy.tolist(),
                static=static.tolist(), couplings=couplings, parity=parity)


def load_paths(path):
    """Load a driver-verified receipt. Energy (Ha) is target-only, s is the IRC grid."""
    reactions = json.loads(Path(path).read_bytes())["T2_reactions"]
    return [
        _extract("R1", reactions["R1_H2_plus_D"]["irc"]),
        _extract("R2", reactions["R2_Malonaldehyde"]["irc"]),
        _extract("R3", reactions["R3_SN2_Cl_CH3Cl"]["irc"]),
        _extract("R4", reactions["R4_Diels_Alder"]["irc"]),
        _extract("R5", reactions["R5_Amide_Peptide_Surrogate"]["ts1_irc"]),
        _extract("R6", reactions["R6_Asym_F_CH2FCl_Selectivity"]["ChA_CCl_disp"]["irc"]),
    ]
