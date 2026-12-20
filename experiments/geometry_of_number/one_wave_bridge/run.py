"""Pre-registered runner and bit-exact deterministic replay harness for Experiment R-X16."""
from __future__ import annotations

import os

for _env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_OUT = REPO_ROOT / "results" / "geometry_of_number" / "one_wave_bridge"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.one_wave_bridge.physics import (
    OneWaveBridgeParams,
    demodulate_and_grad,
    make_init_bundle,
    run_one_wave_system,
    skew_eigh_batch,
    verify_frechet_gradients,
)
from experiments.geometry_of_number.one_wave_bridge.score import evaluate_all_gates
from experiments.geometry_of_number.one_wave_bridge.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    GATE1_Z30_SEEDS,
    GATE1_Z42_SEEDS,
    GATE2_Z30_DISJOINT_25_SEEDS,
    GATE3_Z30_DISJOINT_35_SEEDS,
    GATE4_Z42_DISJOINT_25_SEEDS,
    GATE5_RX14_H2H_SEEDS,
    assert_disjoint_splits,
    make_disjoint_z30_world,
    make_disjoint_z42_world,
    make_rx14_h2h_world,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import (
    AdelicEqParams,
    run_adelic_crystal,
)

# All 14 scientific code, proof, protocol, and imported legacy-dependency files pinned by PIN / replay
BUNDLE_FILES = (
    "experiments/geometry_of_number/one_wave_bridge/PROTOCOL.md",
    "experiments/geometry_of_number/one_wave_bridge/REPLAY.md",
    "experiments/geometry_of_number/one_wave_bridge/__init__.py",
    "experiments/geometry_of_number/one_wave_bridge/worlds.py",
    "experiments/geometry_of_number/one_wave_bridge/physics.py",
    "experiments/geometry_of_number/one_wave_bridge/score.py",
    "experiments/geometry_of_number/one_wave_bridge/run.py",
    "experiments/geometry_of_number/one_wave_bridge/test_one_wave_bridge.py",
    "experiments/geometry_of_number/one_wave_bridge_proof/OneWaveBridge.lean",
    "experiments/geometry_of_number/one_wave_bridge_proof/README.md",
    "experiments/geometry_of_number/one_wave_bridge_proof/check.py",
    "experiments/geometry_of_number/one_wave_bridge_proof/receipt.json",
    "experiments/geometry_of_number/prime_ladder_phase/physics.py",
    "experiments/geometry_of_number/prime_ladder_phase/worlds.py",
)

DETERMINISTIC_FILES = (
    "raw_results.json",
    "verdict.json",
    "summary.json",
    "raw_arrays.npz",
)

TIE_TOL = 1e-12


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _sub_seed(world_seed: int, gate_tag: str, purpose: str) -> int:
    digest = hashlib.sha256(f"rx16:{gate_tag}:{purpose}:{world_seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def compute_bundle_digests(repo_root: Path) -> Tuple[Dict[str, str], str]:
    digests = {rel: _sha256_file(repo_root / rel) for rel in BUNDLE_FILES}
    payload = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return digests, _sha256_bytes(payload)


def git_head_and_clean(repo_root: Path) -> Tuple[str, bool, str]:
    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"]).decode().strip()
    return head, (porcelain == ""), porcelain


def _unique_argmax(scores: np.ndarray, tol: float = TIE_TOL) -> int:
    mx = float(np.max(scores))
    winners = np.flatnonzero(scores >= mx - tol)
    if len(winners) != 1:
        return -1
    return int(winners[0])


def _unique_argmin(dists: np.ndarray, tol: float = TIE_TOL) -> int:
    mn = float(np.min(dists))
    winners = np.flatnonzero(dists <= mn + tol)
    if len(winners) != 1:
        return -1
    return int(winners[0])


def _eval_wr(K: np.ndarray, is_lie: np.ndarray) -> float:
    if not np.any(is_lie):
        return 0.0
    return float(np.mean(K[is_lie]) / max(float(np.mean(K[~is_lie])), 1e-12))


def _eval_wave_translation(
    x: np.ndarray,
    Q: np.ndarray,
    Omega: np.ndarray,
    wave_train_mask: np.ndarray,
    wave_held_sites: np.ndarray,
) -> Dict[str, float]:
    """Evaluate BOTH:
    1. Genuine zero-shot held-pair cross-place translation (`x2q_held`, `q2x_held`, `x2q_held_cos`)
       on `wave_held_sites`, whose pairings (x_i, Q_i) were strictly masked out of F_wave during
       the entire ODE evolution and replicate selection.
    2. Leave-one-out beam reconstruction (`x2q_loo`, `q2x_loo`, `x2q_loo_cos`) across the
       coupled training sites (explicitly distinguished from zero-shot held-pair prediction).
    """
    ev, V = skew_eigh_batch(Omega[None, :, :])
    ev, V = ev[0], V[0]
    Vh = V.conj().T
    Q_tilde = Q @ V.conj()
    U_tilde = np.exp(-1j * x[:, None] * ev[None, :]) * Q_tilde
    U = (U_tilde @ V.T).real
    ph_pos = np.exp(1j * x[:, None] * ev[None, :])

    train_idx = np.flatnonzero(wave_train_mask)
    q_sum_train = np.sum(U[train_idx], axis=0)

    # 1. Genuine zero-shot held-pair translation (uses ONLY q_beam_train)
    nrm_tr = float(np.linalg.norm(q_sum_train))
    x2q_h_ok = 0
    q2x_h_ok = 0
    cos_h_sum = 0.0
    if nrm_tr > 1e-12 and len(wave_held_sites) > 0:
        q_beam_tr = q_sum_train / nrm_tr
        psi_tr = ((ph_pos * (Vh @ q_beam_tr)[None, :]) @ V.T).real  # (W, D)
        for i in wave_held_sites:
            ii = int(i)
            scores_x2q = Q @ psi_tr[ii]
            scores_q2x = psi_tr @ Q[ii]
            if _unique_argmax(scores_x2q) == ii:
                x2q_h_ok += 1
            if _unique_argmax(scores_q2x) == ii:
                q2x_h_ok += 1
            cos_h_sum += float(scores_x2q[ii])
    nh = max(1, len(wave_held_sites))

    # 2. Leave-one-out beam reconstruction on coupled training sites
    x2q_l_ok = 0
    q2x_l_ok = 0
    cos_l_sum = 0.0
    for i in train_idx:
        ii = int(i)
        q_beam = q_sum_train - U[ii]
        nrm = float(np.linalg.norm(q_beam))
        if nrm <= 1e-12:
            continue
        q_beam = q_beam / nrm
        psi = ((ph_pos * (Vh @ q_beam)[None, :]) @ V.T).real
        scores_x2q = Q @ psi[ii]
        scores_q2x = psi @ Q[ii]
        if _unique_argmax(scores_x2q) == ii:
            x2q_l_ok += 1
        if _unique_argmax(scores_q2x) == ii:
            q2x_l_ok += 1
        cos_l_sum += float(scores_x2q[ii])
    nt = max(1, len(train_idx))

    return {
        "x2q_held": float(x2q_h_ok / nh),
        "q2x_held": float(q2x_h_ok / nh),
        "x2q_held_cos": float(cos_h_sum / nh),
        "x2q_loo": float(x2q_l_ok / nt),
        "q2x_loo": float(q2x_l_ok / nt),
        "x2q_loo_cos": float(cos_l_sum / nt),
    }


def _eval_omega_spectrum(x: np.ndarray, perm: np.ndarray, Omega: np.ndarray) -> Dict[str, float]:
    """Exploratory spectral diagnostic: carrier eigenangles per median open-line step (degrees)."""
    dx = np.abs(np.diff(x[perm]))
    med_dx = float(np.median(dx)) if len(dx) > 0 else 0.0
    ev = np.linalg.eigvals(Omega)
    angs = np.sort(np.abs(ev.imag) * med_dx * 180.0 / math.pi)
    pair_angs = angs[1::2]  # one representative per conjugate pair
    return {
        "omega_max_angle_deg": float(np.max(pair_angs)) if len(pair_angs) > 0 else 0.0,
        "omega_n_active_planes": float(np.sum(pair_angs >= 5.0)),
    }


def _eval_metrics(
    W: int,
    M_ar: int,
    perm: np.ndarray,
    lam_targets: np.ndarray,
    ar_held: np.ndarray,
    fi_held: np.ndarray,
    ar_is_lie: np.ndarray,
    fi_is_lie: np.ndarray,
    res: Dict[str, Any],
    has_wave: bool = True,
    wave_train_mask: Optional[np.ndarray] = None,
    wave_held_sites: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    x, lam, b = res["x"], res["lam"], res["b"]
    Q, R = res["Q"], res["R"]

    ar_ok = sum(
        1 for s, d, o in ar_held
        if _unique_argmin(np.abs(x - (math.exp(float(lam[int(o)])) * float(x[int(s)]) + float(b[int(o)])))) == int(d)
    )
    u0s = [
        -float(b[k]) / (math.exp(float(lam[k])) - 1.0)
        for k in range(3, M_ar)
        if abs(math.exp(float(lam[k])) - 1.0) > 1e-2
    ]
    u0 = float(np.median(u0s)) if u0s else 0.0
    step_b = float(b[0]) if abs(float(b[0])) > 1e-6 else 1.0
    n_hat = (x[perm] - u0) / step_b
    abs_err = np.abs(n_hat - np.arange(1, W + 1, dtype=np.float64))
    mae = float(np.mean(abs_err))
    med_ae = float(np.median(abs_err))
    ord_ok = sum(1 for i in range(W) for j in range(i + 1, W) if n_hat[i] < n_hat[j])
    lam_err = float(np.max(np.abs(lam - lam_targets)))

    fi_ok = sum(1 for s, d, o in fi_held if _unique_argmax(Q @ (R[int(o)] @ Q[int(s)])) == int(d))
    fi_cos = float(np.mean([float(Q[int(d)] @ (R[int(o)] @ Q[int(s)])) for s, d, o in fi_held]))
    G = Q @ Q.T
    np.fill_diagonal(G, -2.0)

    if "K_sh_ar_all" in res:
        b_i = int(res["best_idx"])
        K_ar_eval = np.concatenate([res["K_sh_ar_all"][b_i], res["K_ar"]])
        K_fi_eval = np.concatenate([res["K_sh_fi_all"][b_i], res["K_fi"]])
    else:
        K_ar_eval = res["K_ar"]
        K_fi_eval = res["K_fi"]

    out: Dict[str, Optional[float]] = {
        "arch_held": float(ar_ok / max(1, len(ar_held))),
        "ord": float(ord_ok / (W * (W - 1) // 2)),
        "mae": mae,
        "med_ae": med_ae,
        "lam_err": lam_err,
        "fin_held": float(fi_ok / max(1, len(fi_held))),
        "fin_cos": fi_cos,
        "fin_max_cos": float(np.max(G)),
        "wr_ar": _eval_wr(K_ar_eval, ar_is_lie),
        "wr_fi": _eval_wr(K_fi_eval, fi_is_lie),
    }

    if has_wave:
        if wave_train_mask is None or wave_held_sites is None:
            raise ValueError("wave_train_mask and wave_held_sites are required when has_wave=True")
        tr = _eval_wave_translation(x, Q, res["Omega"], wave_train_mask, wave_held_sites)
        sp = _eval_omega_spectrum(x, perm, res["Omega"])
        out["c_wave"] = float(res["mean_c_wave"])
        out["K_wave"] = float(res["mean_K_wave"])
        out.update(tr)
        out.update(sp)
    else:
        # Legacy R-X14 arms have no carrier wave Omega; explicitly record as unavailable (None)
        for k in ("c_wave", "K_wave", "x2q_held", "q2x_held", "x2q_held_cos",
                  "x2q_loo", "q2x_loo", "x2q_loo_cos", "omega_max_angle_deg", "omega_n_active_planes"):
            out[k] = None
    return out


def _roundtrip_npz(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    buf.seek(0)
    with np.load(buf) as data:
        return {k: np.array(data[k], copy=True) for k in data.files}


def _write_deterministic_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for k in sorted(arrays.keys()):
            arr = np.ascontiguousarray(arrays[k])
            buf = io.BytesIO()
            np.lib.format.write_array(buf, arr, allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{k}.npy", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())


def _measure_gauge_invariance() -> Dict[str, float]:
    rng = np.random.default_rng(20260416)
    B, W, D = 2, 12, 12
    x = rng.normal(0.0, 1.0, size=(B, W))
    Q = rng.normal(0.0, 1.0, size=(B, W, D))
    Q /= np.linalg.norm(Q, axis=2, keepdims=True)
    A = rng.normal(0.0, 1.2, size=(B, D, D))
    Om = 0.5 * (A - np.swapaxes(A, -1, -2))
    Wp = np.zeros((B, W, W))
    _, c0, _, _, _ = demodulate_and_grad(x, Q, Om, Wp)

    _, c_tr, _, _, _ = demodulate_and_grad(x + 3.7, Q, Om, Wp)
    _, c_di, _, _, _ = demodulate_and_grad(2.35 * x, Q, Om / 2.35, Wp)

    M = rng.normal(0.0, 1.0, size=(D, D))
    O, _ = np.linalg.qr(M)
    Q_rot = np.einsum("de,bie->bid", O, Q)
    Om_rot = np.einsum("dp,bpq,eq->bde", O, Om, O)
    Om_rot = 0.5 * (Om_rot - np.swapaxes(Om_rot, -1, -2))
    _, c_ro, _, _, _ = demodulate_and_grad(x, Q_rot, Om_rot, Wp)

    pi = rng.permutation(W)
    _, c_pi, _, _, _ = demodulate_and_grad(x[:, pi], Q[:, pi, :], Om, Wp)
    c0_pi = c0[:, pi, :][:, :, pi]

    return {
        "translation_err": float(np.max(np.abs(c_tr - c0))),
        "dilation_err": float(np.max(np.abs(c_di - c0))),
        "rotation_err": float(np.max(np.abs(c_ro - c0))),
        "permutation_err": float(np.max(np.abs(c_pi - c0_pi))),
    }


# =============================================================================
# PER-WORLD WORKER FUNCTIONS (TOP-LEVEL FOR MACOS SPAWN MULTIPROCESSING)
# =============================================================================

STATE_KEYS = ("x", "y", "lam", "bt", "Q", "R", "Omega", "K_ar", "K_fi", "K_wave")


def _state_diff_norm(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    return float(sum(np.linalg.norm(a[k] - b[k]) for k in STATE_KEYS))


def _worker_gate1(args: Tuple[str, int, OneWaveBridgeParams]) -> Dict[str, Any]:
    kind, seed, params = args
    w = make_disjoint_z30_world(seed, 0.25, 0.25) if kind == "z30" else make_disjoint_z42_world(seed, 0.25, 0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, f"g1_{kind}", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)

    res = run_one_wave_system(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=ib, record_audit=True,
        wave_site_mask=w.wave_train_mask,
    )

    # 1. Bit-exact .npz snapshot/restore parity across all 10 state tensors + F
    snap = _roundtrip_npz({k: res[f"{k}_all"] for k in STATE_KEYS})
    t_fin = params.steps_for(w.W) * params.dt_for(w.W)
    rest = run_one_wave_system(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=snap,
        start_time=t_fin, n_steps=0, wave_site_mask=w.wave_train_mask,
    )
    restore_state_diff = float(max(np.max(np.abs(rest[f"{k}_all"] - res[f"{k}_all"])) for k in STATE_KEYS))
    restore_F_diff = float(np.max(np.abs(rest["F_all"] - res["F_all"])))

    # 2. RK2 dt -> dt/2 -> dt/4 convergence starting from the ACTUAL post-cooling state at t = T_auto
    dt0 = params.dt_for(w.W)
    t_auto = params.t_auto()
    n_ref_base = int(round(2.0 / dt0))
    b1 = res["auto_start_snap"]
    r_c = run_one_wave_system(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=b1,
        start_time=t_auto, n_steps=n_ref_base, dt_override=dt0, wave_site_mask=w.wave_train_mask,
    )
    r_f = run_one_wave_system(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=b1,
        start_time=t_auto, n_steps=2 * n_ref_base, dt_override=0.5 * dt0, wave_site_mask=w.wave_train_mask,
    )
    r_u = run_one_wave_system(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=b1,
        start_time=t_auto, n_steps=4 * n_ref_base, dt_override=0.25 * dt0, wave_site_mask=w.wave_train_mask,
    )
    err_cf = _state_diff_norm(r_c, r_f)
    err_fu = _state_diff_norm(r_f, r_u)
    refine_ratio = err_fu / max(err_cf, 1e-15)

    # 3. Same-trajectory full-horizon dt -> dt/2 held-out prediction agreement (requiring valid winners != -1)
    b_idx = int(res["best_idx"])
    bb = {k: ib[k][b_idx : b_idx + 1].copy() for k in STATE_KEYS}
    r_full_f = run_one_wave_system(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=bb,
        start_time=0.0, n_steps=2 * params.steps_for(w.W), dt_override=0.5 * dt0,
        wave_site_mask=w.wave_train_mask,
    )
    agree = 0
    for s, _d, o in w.ar_held:
        o_i = int(o)
        p1 = _unique_argmin(np.abs(res["x"] - (math.exp(float(res["lam"][o_i])) * float(res["x"][int(s)]) + float(res["b"][o_i]))))
        p2 = _unique_argmin(np.abs(r_full_f["x"] - (math.exp(float(r_full_f["lam"][o_i])) * float(r_full_f["x"][int(s)]) + float(r_full_f["b"][o_i]))))
        if p1 != -1 and p1 == p2:
            agree += 1
    for s, _d, o in w.fi_held:
        p1 = _unique_argmax(res["Q"] @ (res["R"][int(o)] @ res["Q"][int(s)]))
        p2 = _unique_argmax(r_full_f["Q"] @ (r_full_f["R"][int(o)] @ r_full_f["Q"][int(s)]))
        if p1 != -1 and p1 == p2:
            agree += 1

    def _x2q_held_preds(x_v: np.ndarray, Q_v: np.ndarray, Om_v: np.ndarray) -> List[int]:
        ev, V = skew_eigh_batch(Om_v[None, :, :])
        ev, V = ev[0], V[0]
        Vh = V.conj().T
        U = ((np.exp(-1j * x_v[:, None] * ev[None, :]) * (Q_v @ V.conj())) @ V.T).real
        q_sum_tr = np.sum(U[np.flatnonzero(w.wave_train_mask)], axis=0)
        nrm = float(np.linalg.norm(q_sum_tr))
        if nrm <= 1e-12:
            return [-1] * len(w.wave_held_sites)
        q_beam = q_sum_tr / nrm
        ph_pos = np.exp(1j * x_v[:, None] * ev[None, :])
        psi = ((ph_pos * (Vh @ q_beam)[None, :]) @ V.T).real
        return [_unique_argmax(Q_v @ psi[int(idx)]) for idx in w.wave_held_sites]

    wp1 = _x2q_held_preds(res["x"], res["Q"], res["Omega"])
    wp2 = _x2q_held_preds(r_full_f["x"], r_full_f["Q"], r_full_f["Omega"])
    for p1, p2 in zip(wp1, wp2):
        if p1 != -1 and p1 == p2:
            agree += 1
    refine_pred_agree = agree / max(1, len(w.ar_held) + len(w.fi_held) + len(w.wave_held_sites))

    return {
        "seed": w.seed,
        "W": w.W,
        "D_compact": w.D_compact,
        "dt": dt0,
        "steps": params.steps_for(w.W),
        **res["audit"],
        "restore_state_diff": restore_state_diff,
        "restore_F_diff": restore_F_diff,
        "refine_err_cf": err_cf,
        "refine_err_fu": err_fu,
        "refine_ratio": refine_ratio,
        "refine_pred_agree": float(refine_pred_agree),
    }


def _worker_gate2(args: Tuple[int, OneWaveBridgeParams, bool]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    seed, params, save_arr = args
    w = make_disjoint_z30_world(seed, frac_lie_ar=0.25, frac_lie_fi=0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, "g2_z30", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    shuf_seed = _sub_seed(seed, "g2_z30", "shuf")

    row: Dict[str, Any] = {"seed": seed, "W": w.W, "D_compact": w.D_compact}
    arrs: Dict[str, np.ndarray] = {}
    for mode, pfx in (
        ("decoupled_reaw", "decoupled"),
        ("one_wave_reaw", "one_wave"),
        ("shuffled_reaw", "shuffled"),
        ("frozen_kw_sham", "frozen_sham"),
    ):
        res = run_one_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode=mode, seed=shuf_seed, init_bundle=ib,
            wave_site_mask=w.wave_train_mask,
        )
        st = _eval_metrics(
            w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie,
            res, has_wave=True, wave_train_mask=w.wave_train_mask, wave_held_sites=w.wave_held_sites,
        )
        for k, v in st.items():
            row[f"{pfx}_{k}"] = v
        if save_arr and pfx in ("one_wave", "shuffled", "decoupled"):
            arrs[f"g2_{pfx}_x"] = res["x"]
            arrs[f"g2_{pfx}_lam"] = res["lam"]
            arrs[f"g2_{pfx}_b"] = res["b"]
            arrs[f"g2_{pfx}_Q"] = res["Q"]
            arrs[f"g2_{pfx}_R"] = res["R"]
            arrs[f"g2_{pfx}_Omega"] = res["Omega"]
            arrs[f"g2_{pfx}_K_wave"] = res["K_wave"]
    if save_arr:
        arrs["g2_perm"] = w.perm
        arrs["g2_wave_held_sites"] = w.wave_held_sites
    return row, arrs


def _worker_gate3(args: Tuple[int, OneWaveBridgeParams, bool]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    seed, params, save_arr = args
    w = make_disjoint_z30_world(seed, frac_lie_ar=0.35, frac_lie_fi=0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, "g3_z30_35", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    shuf_seed = _sub_seed(seed, "g3_z30_35", "shuf")

    row: Dict[str, Any] = {"seed": seed, "W": w.W, "D_compact": w.D_compact}
    arrs: Dict[str, np.ndarray] = {}
    for mode, pfx in (
        ("decoupled_no_reaw", "no_reaw"),
        ("decoupled_reaw", "decoupled"),
        ("one_wave_reaw", "one_wave"),
        ("shuffled_reaw", "shuffled"),
    ):
        res = run_one_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode=mode, seed=shuf_seed, init_bundle=ib,
            wave_site_mask=w.wave_train_mask,
        )
        st = _eval_metrics(
            w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie,
            res, has_wave=True, wave_train_mask=w.wave_train_mask, wave_held_sites=w.wave_held_sites,
        )
        for k, v in st.items():
            row[f"{pfx}_{k}"] = v
        if save_arr and pfx in ("one_wave", "decoupled"):
            arrs[f"g3_{pfx}_x"] = res["x"]
            arrs[f"g3_{pfx}_lam"] = res["lam"]
            arrs[f"g3_{pfx}_Q"] = res["Q"]
            arrs[f"g3_{pfx}_Omega"] = res["Omega"]
    if save_arr:
        arrs["g3_perm"] = w.perm
        arrs["g3_wave_held_sites"] = w.wave_held_sites
    return row, arrs


def _worker_gate4(args: Tuple[int, OneWaveBridgeParams, bool]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    seed, params, save_arr = args
    w = make_disjoint_z42_world(seed, frac_lie_ar=0.25, frac_lie_fi=0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, "g4_z42", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    shuf_seed = _sub_seed(seed, "g4_z42", "shuf")

    row: Dict[str, Any] = {"seed": seed, "W": w.W, "D_compact": w.D_compact}
    arrs: Dict[str, np.ndarray] = {}
    for mode, pfx in (
        ("decoupled_reaw", "decoupled"),
        ("one_wave_reaw", "one_wave"),
        ("shuffled_reaw", "shuffled"),
    ):
        res = run_one_wave_system(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode=mode, seed=shuf_seed, init_bundle=ib,
            wave_site_mask=w.wave_train_mask,
        )
        st = _eval_metrics(
            w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie,
            res, has_wave=True, wave_train_mask=w.wave_train_mask, wave_held_sites=w.wave_held_sites,
        )
        for k, v in st.items():
            row[f"{pfx}_{k}"] = v
        if save_arr and pfx in ("one_wave", "shuffled"):
            arrs[f"g4_z42_{pfx}_x"] = res["x"]
            arrs[f"g4_z42_{pfx}_lam"] = res["lam"]
            arrs[f"g4_z42_{pfx}_b"] = res["b"]
            arrs[f"g4_z42_{pfx}_Q"] = res["Q"]
            arrs[f"g4_z42_{pfx}_R"] = res["R"]
            arrs[f"g4_z42_{pfx}_Omega"] = res["Omega"]
            arrs[f"g4_z42_{pfx}_K_wave"] = res["K_wave"]
    if save_arr:
        arrs["g4_z42_perm"] = w.perm
        arrs["g4_z42_wave_held_sites"] = w.wave_held_sites
    return row, arrs


def _worker_gate5(args: Tuple[int, OneWaveBridgeParams, int, bool]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Gate 5: Dual comparison on exact R-X14 make_adelic_world:
    (a) Matched-schedule bridge-only causal contrast: one_wave vs decoupled_rx16 & shuffled (identical T=85 schedule)
    (b) Whole-system historical benchmark vs legacy R-X14: decoupled_rx14 & hand_wired (exact R-X14 T=60 code).
    """
    seed, params, rx14_steps, save_arr = args
    w = make_rx14_h2h_world(seed)
    all_ar = np.concatenate([w.sh_edges, w.ar_edges], axis=0)
    all_fi = np.concatenate([w.sh_edges, w.fi_edges], axis=0)
    ar_is_lie = np.concatenate([w.sh_is_lie, w.ar_is_lie], axis=0)
    fi_is_lie = np.concatenate([w.sh_is_lie, w.fi_is_lie], axis=0)
    ar_held = np.concatenate([w.sh_held, w.ar_held], axis=0)
    fi_held = np.concatenate([w.sh_held, w.fi_held], axis=0)

    rng_held = np.random.default_rng(_sub_seed(seed, "g5_h2h", "wave_held"))
    wave_held_sites = np.sort(rng_held.choice(w.W, size=4, replace=False)).astype(np.int64)
    wave_train_mask = np.ones(w.W, dtype=bool)
    wave_train_mask[wave_held_sites] = False

    rng_init = np.random.default_rng(_sub_seed(seed, "g5_h2h", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, 8, 6, 5, len(all_ar), len(all_fi), params)
    shuf_seed = _sub_seed(seed, "g5_h2h", "shuf")

    E_sh = len(w.sh_edges)
    rx14_ib = {
        "x": ib["x"], "y": ib["y"], "lam": ib["lam"], "bt": ib["bt"],
        "Q": ib["Q"], "R": ib["R"],
        "K_sh_ar": ib["K_ar"][:, :E_sh], "K_sh_fi": ib["K_fi"][:, :E_sh],
        "K_ar": ib["K_ar"][:, E_sh:], "K_fi": ib["K_fi"][:, E_sh:],
    }
    p_rx14 = AdelicEqParams(steps=rx14_steps, R_batch=params.R_batch)

    row: Dict[str, Any] = {"seed": seed, "W": w.W, "D_compact": 8}
    arrs: Dict[str, np.ndarray] = {}

    # Historical whole-system R-X14 arms (exact legacy T=60 schedule; unsupported wave metrics = None)
    for mode_14, pfx in (("decoupled_places", "decoupled_rx14"), ("live_adelic_eq", "hand_wired")):
        res14 = run_adelic_crystal(w.W, w.sh_edges, w.ar_edges, w.fi_edges, p_rx14, mode=mode_14, init_bundle=rx14_ib)
        st = _eval_metrics(w.W, 6, w.perm, w.lam_targets, ar_held, fi_held, ar_is_lie, fi_is_lie, res14, has_wave=False)
        for k, v in st.items():
            row[f"{pfx}_{k}"] = v

    # Matched-schedule R-X16 arms (exact identical T=85 schedule, re-awakening, and held-pair wave mask)
    for mode_16, pfx in (
        ("decoupled_reaw", "decoupled_rx16"),
        ("one_wave_reaw", "one_wave"),
        ("shuffled_reaw", "shuffled"),
    ):
        res16 = run_one_wave_system(
            w.W, 8, 6, 5, all_ar, all_fi,
            params, mode=mode_16, seed=shuf_seed, init_bundle=ib,
            wave_site_mask=wave_train_mask,
        )
        st = _eval_metrics(
            w.W, 6, w.perm, w.lam_targets, ar_held, fi_held, ar_is_lie, fi_is_lie,
            res16, has_wave=True, wave_train_mask=wave_train_mask, wave_held_sites=wave_held_sites,
        )
        for k, v in st.items():
            row[f"{pfx}_{k}"] = v
        if save_arr and pfx == "one_wave":
            arrs["g5_one_wave_x"] = res16["x"]
            arrs["g5_one_wave_lam"] = res16["lam"]
            arrs["g5_one_wave_Q"] = res16["Q"]
            arrs["g5_one_wave_Omega"] = res16["Omega"]
            arrs["g5_perm"] = w.perm
            arrs["g5_wave_held_sites"] = wave_held_sites

    return row, arrs


def _run_suite(mode: str, workers: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    assert_disjoint_splits()
    if mode == "dev":
        g1_z30_s = (DEV_SEEDS[0],)
        g1_z42_s = (DEV_SEEDS[1],)
        g2_s = DEV_SEEDS[:2]
        g3_s = DEV_SEEDS[:2]
        g4_s = DEV_SEEDS[1:3]
        g5_s = DEV_SEEDS[3:5]
        p_g1 = OneWaveBridgeParams(
            R_batch=2, T_cool=4.0, T_k_fi_start=2.0, T_k_fi_span=2.0,
            T_k_ar_start=2.5, T_k_ar_span=2.0, T_reaw=5.0,
            T_wave_on=6.0, T_lock_end=7.5, T_win_open_end=9.0,
            T_kw_start=8.0, T_kw_span=1.0, T_end=12.0,
        )
        p_z30 = OneWaveBridgeParams(R_batch=2, T_end=85.0)
        p_z42 = OneWaveBridgeParams(R_batch=2, T_end=85.0)
        rx14_steps = 6000
    else:
        g1_z30_s = GATE1_Z30_SEEDS
        g1_z42_s = GATE1_Z42_SEEDS
        g2_s = GATE2_Z30_DISJOINT_25_SEEDS
        g3_s = GATE3_Z30_DISJOINT_35_SEEDS
        g4_s = GATE4_Z42_DISJOINT_25_SEEDS
        g5_s = GATE5_RX14_H2H_SEEDS
        p_g1 = OneWaveBridgeParams(R_batch=2, T_end=85.0)
        p_z30 = OneWaveBridgeParams(R_batch=6, T_end=85.0)
        p_z42 = OneWaveBridgeParams(R_batch=6, T_end=85.0)
        rx14_steps = 6000

    frechet_audit = {
        "d8": verify_frechet_gradients(D=8, W=12),
        "d12": verify_frechet_gradients(D=12, W=14),
    }
    gauge_audit = _measure_gauge_invariance()

    arrays: Dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        f_g4 = [ex.submit(_worker_gate4, (s, p_z42, i == 0)) for i, s in enumerate(g4_s)]
        f_g1_z42 = [ex.submit(_worker_gate1, ("z42", s, p_g1)) for s in g1_z42_s]
        f_g1_z30 = [ex.submit(_worker_gate1, ("z30", s, p_g1)) for s in g1_z30_s]
        f_g2 = [ex.submit(_worker_gate2, (s, p_z30, i == 0)) for i, s in enumerate(g2_s)]
        f_g3 = [ex.submit(_worker_gate3, (s, p_z30, i == 0)) for i, s in enumerate(g3_s)]
        f_g5 = [ex.submit(_worker_gate5, (s, p_z30, rx14_steps, i == 0)) for i, s in enumerate(g5_s)]

        g1_z30 = [f.result() for f in f_g1_z30]
        g1_z42 = [f.result() for f in f_g1_z42]
        g2_res = [f.result() for f in f_g2]
        g3_res = [f.result() for f in f_g3]
        g4_res = [f.result() for f in f_g4]
        g5_res = [f.result() for f in f_g5]

    for res_list in (g2_res, g3_res, g4_res, g5_res):
        for _, arrs in res_list:
            arrays.update(arrs)

    raw = {
        "experiment": "R-X16",
        "mode": mode,
        "params_ref": {
            "r": p_z30.r,
            "r_wave": p_z30.r_wave,
            "w_site_budget": p_z30.w_site_budget,
            "T_cool": p_z30.T_cool,
            "T_reaw": p_z30.T_reaw,
            "T_wave_on": p_z30.T_wave_on,
            "T_lock_end": p_z30.T_lock_end,
            "T_win_open_end": p_z30.T_win_open_end,
            "T_auto": p_z30.t_auto(),
            "T_end": p_z30.T_end,
            "dt_z30": p_z30.dt_for(30),
            "dt_z42": p_z42.dt_for(42),
            "R_batch_z30": p_z30.R_batch,
            "R_batch_z42": p_z42.R_batch,
        },
        "gate1": {
            "z30": g1_z30,
            "z42": g1_z42,
            "frechet": frechet_audit,
            "gauge": gauge_audit,
        },
        "gate2": [p[0] for p in g2_res],
        "gate3": [p[0] for p in g3_res],
        "gate4": [p[0] for p in g4_res],
        "gate5": [p[0] for p in g5_res],
    }
    return raw, arrays


def _write_outputs(
    out_dir: Path,
    raw: Dict[str, Any],
    verdict: Dict[str, Any],
    summary: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    execution_pin: str,
    bundle_digests: Dict[str, str],
    bundle_sha256: str,
    wall_s: float,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_results.json"
    ver_path = out_dir / "verdict.json"
    sum_path = out_dir / "summary.json"
    npz_path = out_dir / "raw_arrays.npz"
    man_path = out_dir / "manifest.json"
    sha_path = out_dir / "receipts.sha256"
    tel_path = out_dir / "runtime_telemetry.json"

    raw_path.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    ver_path.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_deterministic_npz(npz_path, arrays)

    det_digests = {name: _sha256_file(out_dir / name) for name in DETERMINISTIC_FILES}
    manifest = {
        "experiment": "R-X16",
        "mode": raw["mode"],
        "execution_pin_commit": execution_pin,
        "pre_run_bundle_sha256": bundle_sha256,
        "bundle_files_sha256": bundle_digests,
        "deterministic_artifacts_sha256": det_digests,
        "production_seed_count": len(ALL_PRODUCTION_SEEDS),
    }
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    lines = [f"{det_digests[n]}  {n}" for n in DETERMINISTIC_FILES]
    lines.append(f"{_sha256_file(man_path)}  manifest.json")
    sha_path.write_text("\n".join(lines) + "\n")

    rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    telemetry = {
        "wall_seconds": round(wall_s, 3),
        "ru_maxrss_native": rss_bytes,
        "platform": sys.platform,
        "python": sys.version.split()[0],
    }
    tel_path.write_text(json.dumps(telemetry, indent=2, sort_keys=True) + "\n")
    return det_digests


def verify_replay_pin(repo_root: Path, expected_manifest: Dict[str, Any]) -> None:
    head, clean, porcelain = git_head_and_clean(repo_root)
    if not clean:
        raise RuntimeError(f"Replay requires clean Git HEAD; dirty tree:\n{porcelain}")
    pin = expected_manifest["execution_pin_commit"]
    rc = subprocess.run(["git", "-C", str(repo_root), "merge-base", "--is-ancestor", pin, head]).returncode
    if rc != 0:
        raise RuntimeError(f"Archived execution_pin_commit {pin} is not an ancestor of HEAD {head}")
    diff = subprocess.check_output(
        ["git", "-C", str(repo_root), "diff", f"{pin}..{head}", "--", *BUNDLE_FILES]
    ).decode().strip()
    if diff:
        raise RuntimeError(f"Replay detected code/proof drift since execution pin {pin}")
    if expected_manifest.get("mode") != "production":
        raise RuntimeError(f"Replay expects archived mode='production', got {expected_manifest.get('mode')!r}")
    live_digests, live_bundle = compute_bundle_digests(repo_root)
    if live_digests != expected_manifest.get("bundle_files_sha256") or live_bundle != expected_manifest["pre_run_bundle_sha256"]:
        raise RuntimeError("pre_run_bundle_sha256 mismatch")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev", "production", "replay"), required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--expected", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="Allow overwriting existing deterministic outputs in --out")
    args = ap.parse_args()

    head, clean, porcelain = git_head_and_clean(REPO_ROOT)

    if args.mode == "production":
        if not clean:
            raise RuntimeError(f"Confirmatory production run requires clean Git HEAD:\n{porcelain}")
        bundle_digests, bundle_sha = compute_bundle_digests(REPO_ROOT)
        if not args.force:
            existing = [
                n for n in (DETERMINISTIC_FILES + ("manifest.json", "receipts.sha256"))
                if (args.out / n).exists()
            ]
            if existing:
                raise RuntimeError(
                    f"Refusing to overwrite archived deterministic outputs in {args.out}: {existing}"
                )
        t0 = time.perf_counter()
        raw, arrays = _run_suite("production", args.workers)
        verdict, summary = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        _write_outputs(args.out, raw, verdict, summary, arrays, head, bundle_digests, bundle_sha, wall_s)
        print(
            f"PRODUCTION COMPLETE in {wall_s:.1f}s | overall_pass={verdict['overall_pass']} "
            f"({verdict['n_gates_passed']}/5 gates, {verdict['n_checks_passed']}/{verdict['n_checks_total']} checks) "
            f"| pin={head[:12]} | bundle={bundle_sha[:12]}"
        )
        for i in range(1, 6):
            g = verdict["gates"][f"gate{i}"]
            print(f"  Gate {i}: {'PASS' if g['pass'] else 'FAIL'} ({sum(g['checks'].values())}/{len(g['checks'])})")

    elif args.mode == "dev":
        t0 = time.perf_counter()
        raw, arrays = _run_suite("dev", args.workers)
        verdict, summary = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        if args.out != DEFAULT_OUT:
            bundle_digests, bundle_sha = compute_bundle_digests(REPO_ROOT)
            _write_outputs(args.out, raw, verdict, summary, arrays, head, bundle_digests, bundle_sha, wall_s)
        print(
            f"DEV SMOKE COMPLETE in {wall_s:.1f}s | overall_pass={verdict['overall_pass']} "
            f"({verdict['n_gates_passed']}/5 gates, {verdict['n_checks_passed']}/{verdict['n_checks_total']} checks)"
        )
        for i in range(1, 6):
            g = verdict["gates"][f"gate{i}"]
            failed = [k for k, v in g["checks"].items() if not v]
            print(
                f"  Gate {i}: {'PASS' if g['pass'] else 'FAIL'} ({sum(g['checks'].values())}/{len(g['checks'])})"
                + (f" failed={failed}" if failed else "")
            )

    elif args.mode == "replay":
        exp_dir = args.expected
        exp_manifest = json.loads((exp_dir / "manifest.json").read_text())
        verify_replay_pin(REPO_ROOT, exp_manifest)
        bundle_digests, bundle_sha = compute_bundle_digests(REPO_ROOT)
        t0 = time.perf_counter()
        raw, arrays = _run_suite("production", args.workers)
        verdict, summary = evaluate_all_gates(raw)
        wall_s = time.perf_counter() - t0
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_outputs(tmp_dir, raw, verdict, summary, arrays, exp_manifest["execution_pin_commit"], bundle_digests, bundle_sha, wall_s)
            for fname in DETERMINISTIC_FILES + ("manifest.json", "receipts.sha256"):
                got_h = _sha256_file(tmp_dir / fname)
                exp_h = _sha256_file(exp_dir / fname)
                if got_h != exp_h:
                    raise RuntimeError(f"REPLAY MISMATCH on {fname}: got {got_h} != expected {exp_h}")
        print(
            f"REPLAY PASS (100% BIT-EXACT across all artifacts) in {wall_s:.1f}s "
            f"| pin={exp_manifest['execution_pin_commit'][:12]} | bundle={bundle_sha[:12]}"
        )


if __name__ == "__main__":
    main()
