"""Clean confirmatory runner & bit-exact deterministic replay harness for Experiment R-X17."""
from __future__ import annotations

import os
# Pin single-threaded BLAS BEFORE importing NumPy for bit-exact deterministic replay
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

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

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.adiabatic_one_wave.physics import (
    AdiabaticOneWaveParams,
    demodulate_and_grad,
    make_init_bundle,
    run_adiabatic_one_wave,
    skew_eigh_batch,
    verify_frechet_gradients,
)
from experiments.geometry_of_number.adiabatic_one_wave.score import evaluate_all_gates
from experiments.geometry_of_number.adiabatic_one_wave.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    GATE1_Z30_SEEDS,
    GATE1_Z42_SEEDS,
    GATE2_Z30_DISJOINT_25_SEEDS,
    GATE3_Z30_DISJOINT_35_SEEDS,
    GATE4_Z42_DISJOINT_25_SEEDS,
    assert_disjoint_splits,
    make_disjoint_z30_world,
    make_disjoint_z42_world,
)

RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "adiabatic_one_wave"

# Every code, protocol, replay, test, Lean proof, and imported local dependency file
BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/adiabatic_one_wave/PROTOCOL.md",
    "experiments/geometry_of_number/adiabatic_one_wave/REPLAY.md",
    "experiments/geometry_of_number/adiabatic_one_wave/__init__.py",
    "experiments/geometry_of_number/adiabatic_one_wave/worlds.py",
    "experiments/geometry_of_number/adiabatic_one_wave/physics.py",
    "experiments/geometry_of_number/adiabatic_one_wave/score.py",
    "experiments/geometry_of_number/adiabatic_one_wave/run.py",
    "experiments/geometry_of_number/adiabatic_one_wave/test_adiabatic_one_wave.py",
    "experiments/geometry_of_number/adiabatic_one_wave_proof/AdiabaticOneWave.lean",
    "experiments/geometry_of_number/adiabatic_one_wave_proof/README.md",
    "experiments/geometry_of_number/adiabatic_one_wave_proof/check.py",
    "experiments/geometry_of_number/adiabatic_one_wave_proof/receipt.json",
    "experiments/geometry_of_number/prime_ladder_phase/__init__.py",
    "experiments/geometry_of_number/prime_ladder_phase/physics.py",
)

STATE_KEYS: Tuple[str, ...] = ("x", "y", "lam", "bt", "Q", "R", "Omega", "K_ar", "K_fi", "K_wave")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def compute_bundle_digests(repo_root: Path = REPO_ROOT) -> Tuple[Dict[str, str], str]:
    per_file: Dict[str, str] = {}
    h = hashlib.sha256()
    for rel in BUNDLE_FILES:
        p = repo_root / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing bundle file: {rel}")
        d = _sha256_file(p)
        per_file[rel] = d
        h.update(f"{rel}:{d}\n".encode("utf-8"))
    return per_file, h.hexdigest()


def _git_status(repo_root: Path = REPO_ROOT) -> Tuple[str, bool]:
    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"]).decode().strip()
    return head, (len(porcelain) == 0)


def _sub_seed(seed: int, gate: str, tag: str) -> int:
    digest = hashlib.sha256(f"RX17:{gate}:{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def _unique_argmax(scores: np.ndarray, tol: float = 1e-12) -> int:
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0 or not np.all(np.isfinite(s)):
        return -1
    order = np.argsort(s)
    best = int(order[-1])
    if s.size > 1 and float(s[best] - s[int(order[-2])]) <= tol:
        return -1
    return best


def _unique_argmin(dists: np.ndarray, tol: float = 1e-12) -> int:
    d = np.asarray(dists, dtype=np.float64)
    if d.size == 0 or not np.all(np.isfinite(d)):
        return -1
    order = np.argsort(d)
    best = int(order[0])
    if d.size > 1 and float(d[int(order[1])] - d[best]) <= tol:
        return -1
    return best


def _eval_wave_translation(
    x: np.ndarray,
    Q: np.ndarray,
    Omega: np.ndarray,
    wave_train_mask: np.ndarray,
    wave_held_sites: np.ndarray,
) -> Dict[str, float]:
    """Evaluate BOTH strictly out-of-sample held-site translation (x2q_held, q2x_held, held_trans)
    AND training-site leave-one-out diagnostics (x2q_loo, q2x_loo)."""
    W = len(x)
    ev, V = skew_eigh_batch(Omega[None, :, :])
    ev, V = ev[0], V[0]
    Vh = V.conj().T
    Qt = Q @ V.conj()
    ph_neg = np.exp(-1j * x[:, None] * ev[None, :])
    U = ((ph_neg * Qt) @ V.T).real

    tr_idx = np.flatnonzero(np.asarray(wave_train_mask, dtype=bool))
    if len(tr_idx) == 0:
        raise ValueError("Empty wave training set")

    # 1. Strictly out-of-sample held-site translation (beam formed ONLY from training sites)
    q_sum_tr = np.sum(U[tr_idx], axis=0)
    nrm_tr = float(np.linalg.norm(q_sum_tr))
    x2q_h_ok = 0
    q2x_h_ok = 0
    x2q_h_cos = 0.0
    if nrm_tr > 1e-12:
        q_beam_tr = q_sum_tr / nrm_tr
        ph_pos = np.exp(1j * x[:, None] * ev[None, :])
        psi_all = ((ph_pos * (Vh @ q_beam_tr)[None, :]) @ V.T).real
        for idx in wave_held_sites:
            i = int(idx)
            q_pred = psi_all[i]
            x2q_h_cos += float(np.dot(Q[i], q_pred))
            if _unique_argmax(Q @ q_pred) == i:
                x2q_h_ok += 1
            if _unique_argmax(psi_all @ Q[i]) == i:
                q2x_h_ok += 1
    n_h = max(1, len(wave_held_sites))
    x2q_held = x2q_h_ok / n_h
    q2x_held = q2x_h_ok / n_h
    held_trans = 0.5 * (x2q_held + q2x_held)

    # 2. Training-site leave-one-out diagnostic
    x2q_l_ok = 0
    q2x_l_ok = 0
    x2q_l_cos = 0.0
    ph_pos = np.exp(1j * x[:, None] * ev[None, :])
    for idx in tr_idx:
        i = int(idx)
        q_loo = q_sum_tr - U[i]
        nrm = float(np.linalg.norm(q_loo))
        if nrm <= 1e-12:
            continue
        q_beam = q_loo / nrm
        psi_i = ((ph_pos * (Vh @ q_beam)[None, :]) @ V.T).real
        x2q_l_cos += float(np.dot(Q[i], psi_i[i]))
        if _unique_argmax(Q @ psi_i[i]) == i:
            x2q_l_ok += 1
        if _unique_argmax(psi_i @ Q[i]) == i:
            q2x_l_ok += 1
    n_tr = max(1, len(tr_idx))
    return {
        "x2q_held": float(x2q_held),
        "q2x_held": float(q2x_held),
        "held_trans": float(held_trans),
        "x2q_held_cos": float(x2q_h_cos / n_h),
        "x2q_loo": float(x2q_l_ok / n_tr),
        "q2x_loo": float(q2x_l_ok / n_tr),
        "x2q_loo_cos": float(x2q_l_cos / n_tr),
    }


def _eval_omega_spectrum(x: np.ndarray, Omega: np.ndarray, perm: np.ndarray) -> Dict[str, float]:
    """Exploratory carrier-eigenangle spectroscopy (dimensionless step-angle in degrees)."""
    x_can = x[perm]
    n_int = np.arange(1, len(x_can) + 1, dtype=np.float64)
    slope, _ = np.polyfit(n_int, x_can, 1)
    a_step = abs(float(slope))
    ev, _ = skew_eigh_batch(Omega[None, :, :])
    pos_ev = np.sort(ev[0][ev[0] > 1e-9])
    step_angles_deg = pos_ev * a_step * (180.0 / math.pi)
    max_ang = float(np.max(step_angles_deg)) if len(step_angles_deg) > 0 else 0.0
    n_active = float(np.sum(step_angles_deg >= 5.0))
    return {"omega_max_angle_deg": max_ang, "omega_n_active_planes": n_active}


def _eval_wr(K: np.ndarray, is_lie: np.ndarray) -> float:
    t_mask = ~np.asarray(is_lie, dtype=bool)
    l_mask = np.asarray(is_lie, dtype=bool)
    if not np.any(l_mask):
        return 0.0
    return float(np.mean(K[l_mask]) / max(float(np.mean(K[t_mask])), 1e-12))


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
    wave_train_mask: np.ndarray,
    wave_held_sites: np.ndarray,
) -> Dict[str, float]:
    x = res["x"]
    lam = res["lam"]
    b = res["b"]
    Q = res["Q"]
    R = res["R"]
    Omega = res["Omega"]

    ar_ok = 0
    for s, d, o in ar_held:
        o_i = int(o)
        pred_x = math.exp(float(lam[o_i])) * float(x[int(s)]) + float(b[o_i])
        if _unique_argmin(np.abs(x - pred_x)) == int(d):
            ar_ok += 1
    arch_held = ar_ok / max(1, len(ar_held))

    fi_ok = 0
    fi_cos = 0.0
    for s, d, o in fi_held:
        pred_q = R[int(o)] @ Q[int(s)]
        fi_cos += float(np.dot(Q[int(d)], pred_q))
        if _unique_argmax(Q @ pred_q) == int(d):
            fi_ok += 1
    fin_held = fi_ok / max(1, len(fi_held))
    fin_cos = fi_cos / max(1, len(fi_held))
    G = Q @ Q.T
    np.fill_diagonal(G, -2.0)
    fin_max_cos = float(np.max(G))

    x_can = x[perm]
    conc = 0
    tot = 0
    for i in range(W):
        for j in range(i + 1, W):
            tot += 1
            if x_can[j] > x_can[i]:
                conc += 1
    ord_acc = max(conc / tot, 1.0 - conc / tot)

    lam_err = float(np.max(np.abs(lam[3:M_ar] - lam_targets[3:M_ar])))

    n_int = np.arange(1, W + 1, dtype=np.float64)
    A_mat = np.column_stack([x_can, np.ones(W)])
    best_med = float("inf")
    best_mae = float("inf")
    for target in (n_int, n_int[::-1]):
        coef, *_ = np.linalg.lstsq(A_mat, target, rcond=None)
        ae = np.abs(A_mat @ coef - target)
        med = float(np.median(ae))
        if med < best_med:
            best_med = med
            best_mae = float(np.mean(ae))

    tr = _eval_wave_translation(x, Q, Omega, wave_train_mask, wave_held_sites)
    sp = _eval_omega_spectrum(x, Omega, perm)

    return {
        "arch_held": float(arch_held),
        "fin_held": float(fin_held),
        "fin_cos": float(fin_cos),
        "fin_max_cos": float(fin_max_cos),
        "ord": float(ord_acc),
        "lam_err": float(lam_err),
        "med_ae": float(best_med),
        "mae": float(best_mae),
        "wr_ar": _eval_wr(res["K_ar"], ar_is_lie),
        "wr_fi": _eval_wr(res["K_fi"], fi_is_lie),
        "c_wave": float(res["mean_c_wave"]),
        "K_wave": float(res["mean_K_wave"]),
        **tr,
        **sp,
    }


def _state_diff_norm(r1: Dict[str, Any], r2: Dict[str, Any]) -> float:
    return float(math.sqrt(sum(float(np.sum((r1[f"{k}_all"] - r2[f"{k}_all"]) ** 2)) for k in STATE_KEYS)))


def _roundtrip_npz(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for k in sorted(arrays.keys()):
            arr = np.ascontiguousarray(arrays[k])
            abuf = io.BytesIO()
            np.lib.format.write_array(abuf, arr, allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{k}.npy", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, abuf.getvalue())
    buf.seek(0)
    out: Dict[str, np.ndarray] = {}
    with zipfile.ZipFile(buf, mode="r") as zf:
        for name in sorted(zf.namelist()):
            with zf.open(name) as fp:
                out[name[:-4]] = np.lib.format.read_array(fp, allow_pickle=False)
    return out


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
    rng = np.random.default_rng(20260417)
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


def _worker_gate1(args: Tuple[str, int, AdiabaticOneWaveParams]) -> Dict[str, Any]:
    kind, seed, params = args
    w = make_disjoint_z30_world(seed, 0.25, 0.25) if kind == "z30" else make_disjoint_z42_world(seed, 0.25, 0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, f"g1_{kind}", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)

    res = run_adiabatic_one_wave(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=ib, record_audit=True,
        wave_site_mask=w.wave_train_mask,
    )

    # 1. Bit-exact .npz snapshot/restore parity across all 10 state tensors + F
    snap = _roundtrip_npz({k: res[f"{k}_all"] for k in STATE_KEYS})
    t_fin = params.steps_for(w.W) * params.dt_for(w.W)
    rest = run_adiabatic_one_wave(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=snap,
        start_time=t_fin, n_steps=0, wave_site_mask=w.wave_train_mask,
    )
    restore_state_diff = float(max(np.max(np.abs(rest[f"{k}_all"] - res[f"{k}_all"])) for k in STATE_KEYS))
    restore_F_diff = float(np.max(np.abs(rest["F_all"] - res["F_all"])))

    # 2. FULL autonomous-window [T_auto, T_end] (20.0 units) dt -> dt/2 -> dt/4 RK2 convergence
    #    and held-out prediction agreement on the settled winning replicate best_idx!
    dt0 = params.dt_for(w.W)
    t_auto = params.t_auto()
    n_auto_base = int(round((params.T_end - t_auto) / dt0))
    b_snap = res["auto_start_snap_best"]
    r_c = run_adiabatic_one_wave(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=b_snap,
        start_time=t_auto, n_steps=n_auto_base, dt_override=dt0, wave_site_mask=w.wave_train_mask,
    )
    r_f = run_adiabatic_one_wave(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=b_snap,
        start_time=t_auto, n_steps=2 * n_auto_base, dt_override=0.5 * dt0, wave_site_mask=w.wave_train_mask,
    )
    r_u = run_adiabatic_one_wave(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave_reaw", init_bundle=b_snap,
        start_time=t_auto, n_steps=4 * n_auto_base, dt_override=0.25 * dt0, wave_site_mask=w.wave_train_mask,
    )
    err_cf = _state_diff_norm(r_c, r_f)
    err_fu = _state_diff_norm(r_f, r_u)
    refine_ratio = err_fu / max(err_cf, 1e-15)

    agree = 0
    for s, _d, o in w.ar_held:
        o_i = int(o)
        p1 = _unique_argmin(np.abs(r_c["x"] - (math.exp(float(r_c["lam"][o_i])) * float(r_c["x"][int(s)]) + float(r_c["b"][o_i]))))
        p2 = _unique_argmin(np.abs(r_f["x"] - (math.exp(float(r_f["lam"][o_i])) * float(r_f["x"][int(s)]) + float(r_f["b"][o_i]))))
        if p1 != -1 and p1 == p2:
            agree += 1
    for s, _d, o in w.fi_held:
        p1 = _unique_argmax(r_c["Q"] @ (r_c["R"][int(o)] @ r_c["Q"][int(s)]))
        p2 = _unique_argmax(r_f["Q"] @ (r_f["R"][int(o)] @ r_f["Q"][int(s)]))
        if p1 != -1 and p1 == p2:
            agree += 1

    def _wave_held_preds(x_v: np.ndarray, Q_v: np.ndarray, Om_v: np.ndarray) -> List[int]:
        ev, V = skew_eigh_batch(Om_v[None, :, :])
        ev, V = ev[0], V[0]
        Vh = V.conj().T
        U = ((np.exp(-1j * x_v[:, None] * ev[None, :]) * (Q_v @ V.conj())) @ V.T).real
        q_sum_tr = np.sum(U[np.flatnonzero(w.wave_train_mask)], axis=0)
        nrm = float(np.linalg.norm(q_sum_tr))
        if nrm <= 1e-12:
            return [-1] * (2 * len(w.wave_held_sites))
        q_beam = q_sum_tr / nrm
        ph_pos = np.exp(1j * x_v[:, None] * ev[None, :])
        psi = ((ph_pos * (Vh @ q_beam)[None, :]) @ V.T).real
        preds: List[int] = []
        for idx in w.wave_held_sites:
            i = int(idx)
            preds.append(_unique_argmax(Q_v @ psi[i]))
            preds.append(_unique_argmax(psi @ Q_v[i]))
        return preds

    wp1 = _wave_held_preds(r_c["x"], r_c["Q"], r_c["Omega"])
    wp2 = _wave_held_preds(r_f["x"], r_f["Q"], r_f["Omega"])
    for p1, p2 in zip(wp1, wp2):
        if p1 != -1 and p1 == p2:
            agree += 1
    refine_pred_agree = agree / max(1, len(w.ar_held) + len(w.fi_held) + 2 * len(w.wave_held_sites))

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


def _worker_bridge(
    args: Tuple[str, int, AdiabaticOneWaveParams, bool]
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    gate_tag, seed, params, save_arr = args
    if gate_tag == "g2":
        w = make_disjoint_z30_world(seed, frac_lie_ar=0.25, frac_lie_fi=0.25)
        arms = (
            ("decoupled_reaw", "decoupled"),
            ("one_wave_reaw", "one_wave"),
            ("shuffled_reaw", "shuffled"),
            ("frozen_kw_sham", "frozen_sham"),
        )
    elif gate_tag == "g3":
        w = make_disjoint_z30_world(seed, frac_lie_ar=0.35, frac_lie_fi=0.25)
        arms = (
            ("decoupled_reaw", "decoupled"),
            ("one_wave_reaw", "one_wave"),
            ("shuffled_reaw", "shuffled"),
        )
    elif gate_tag == "g4":
        w = make_disjoint_z42_world(seed, frac_lie_ar=0.25, frac_lie_fi=0.25)
        arms = (
            ("decoupled_reaw", "decoupled"),
            ("one_wave_reaw", "one_wave"),
            ("shuffled_reaw", "shuffled"),
        )
    else:
        raise ValueError(f"Unknown gate_tag: {gate_tag}")

    rng_init = np.random.default_rng(_sub_seed(seed, gate_tag, "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    shuf_seed = _sub_seed(seed, gate_tag, "shuf")

    row: Dict[str, Any] = {"seed": seed, "W": w.W, "D_compact": w.D_compact}
    arrs: Dict[str, np.ndarray] = {}
    for mode, pfx in arms:
        res = run_adiabatic_one_wave(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode=mode, seed=shuf_seed, init_bundle=ib,
            wave_site_mask=w.wave_train_mask,
        )
        m = _eval_metrics(
            w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held,
            w.ar_is_lie, w.fi_is_lie, res, w.wave_train_mask, w.wave_held_sites,
        )
        for k, v in m.items():
            row[f"{pfx}_{k}"] = v
        if save_arr and pfx in ("one_wave", "shuffled", "decoupled"):
            arrs[f"{gate_tag}_{pfx}_x"] = res["x"]
            arrs[f"{gate_tag}_{pfx}_Q"] = res["Q"]
            arrs[f"{gate_tag}_{pfx}_Omega"] = res["Omega"]
            arrs[f"{gate_tag}_{pfx}_K_wave"] = res["K_wave"]
            arrs[f"{gate_tag}_{pfx}_lam"] = res["lam"]
    if save_arr:
        arrs[f"{gate_tag}_perm"] = w.perm
        arrs[f"{gate_tag}_wave_held_sites"] = w.wave_held_sites
    return row, arrs


def _run_suite(mode: str, workers: int, params: AdiabaticOneWaveParams) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    assert_disjoint_splits()
    if mode == "dev":
        g1_z30_s = (DEV_SEEDS[0],)
        g1_z42_s = (DEV_SEEDS[1],)
        g2_s = DEV_SEEDS[0:2]
        g3_s = DEV_SEEDS[2:4]
        g4_s = DEV_SEEDS[4:6]
    else:
        g1_z30_s = GATE1_Z30_SEEDS
        g1_z42_s = GATE1_Z42_SEEDS
        g2_s = GATE2_Z30_DISJOINT_25_SEEDS
        g3_s = GATE3_Z30_DISJOINT_35_SEEDS
        g4_s = GATE4_Z42_DISJOINT_25_SEEDS

    frechet = {
        "D8": verify_frechet_gradients(D=8, W=10),
        "D12": verify_frechet_gradients(D=12, W=12),
    }
    rng0 = np.random.default_rng(77717)
    x0 = rng0.normal(0.0, 1.0, size=(1, 8))
    Q0 = rng0.normal(0.0, 1.0, size=(1, 8, 8))
    Q0 /= np.linalg.norm(Q0, axis=2, keepdims=True)
    Wp0 = np.ones((1, 8, 8)) - np.eye(8)[None, :, :]
    _, _, gQ0, gx0, gOm0 = demodulate_and_grad(x0, Q0, np.zeros((1, 8, 8)), Wp0)
    eps = 1e-6
    def _eval_s0(xv, Qv, Omv):
        _, c_, _, _, _ = demodulate_and_grad(xv, Qv, Omv, Wp0)
        return 0.5 * float(np.sum(Wp0 * c_))
    dx0 = rng0.normal(0.0, 1.0, size=x0.shape)
    dQ0 = rng0.normal(0.0, 1.0, size=Q0.shape)
    dA0 = rng0.normal(0.0, 1.0, size=(1, 8, 8))
    dOm0 = 0.5 * (dA0 - np.swapaxes(dA0, -1, -2))
    frechet["zero_Om"] = {
        "err_x": float(abs((_eval_s0(x0 + eps * dx0, Q0, np.zeros((1, 8, 8))) - _eval_s0(x0 - eps * dx0, Q0, np.zeros((1, 8, 8)))) / (2 * eps) - float(np.sum(gx0 * dx0))) / max(1.0, abs(float(np.sum(gx0 * dx0))))),
        "err_Q": float(abs((_eval_s0(x0, Q0 + eps * dQ0, np.zeros((1, 8, 8))) - _eval_s0(x0, Q0 - eps * dQ0, np.zeros((1, 8, 8)))) / (2 * eps) - float(np.sum(gQ0 * dQ0))) / max(1.0, abs(float(np.sum(gQ0 * dQ0))))),
        "err_Om": float(abs((_eval_s0(x0, Q0, eps * dOm0) - _eval_s0(x0, Q0, -eps * dOm0)) / (2 * eps) - float(np.sum(gOm0 * dOm0))) / max(1.0, abs(float(np.sum(gOm0 * dOm0))))),
    }
    gauge = _measure_gauge_invariance()

    # Unified longest-first worker pool (zero inter-gate barriers; deterministic index assembly)
    g1_z30_rows: List[Optional[Dict[str, Any]]] = [None] * len(g1_z30_s)
    g1_z42_rows: List[Optional[Dict[str, Any]]] = [None] * len(g1_z42_s)
    g2_res: List[Optional[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]] = [None] * len(g2_s)
    g3_res: List[Optional[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]] = [None] * len(g3_s)
    g4_res: List[Optional[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]] = [None] * len(g4_s)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = []
        # Heaviest first: Gate 4 (W=42, SO(12), 3 arms), Gate 1 Z_42, Gate 2 (W=30, 4 arms), Gate 3 (W=30, 3 arms), Gate 1 Z_30
        for idx, s in enumerate(g4_s):
            futs.append(("g4", idx, ex.submit(_worker_bridge, ("g4", s, params, idx == 0))))
        for idx, s in enumerate(g1_z42_s):
            futs.append(("g1_z42", idx, ex.submit(_worker_gate1, ("z42", s, params))))
        for idx, s in enumerate(g2_s):
            futs.append(("g2", idx, ex.submit(_worker_bridge, ("g2", s, params, idx == 0))))
        for idx, s in enumerate(g3_s):
            futs.append(("g3", idx, ex.submit(_worker_bridge, ("g3", s, params, idx == 0))))
        for idx, s in enumerate(g1_z30_s):
            futs.append(("g1_z30", idx, ex.submit(_worker_gate1, ("z30", s, params))))

        for tag, idx, fut in futs:
            val = fut.result()
            if tag == "g1_z30":
                g1_z30_rows[idx] = val
            elif tag == "g1_z42":
                g1_z42_rows[idx] = val
            elif tag == "g2":
                g2_res[idx] = val
            elif tag == "g3":
                g3_res[idx] = val
            elif tag == "g4":
                g4_res[idx] = val

    saved_arrays: Dict[str, np.ndarray] = {}
    for bucket in (g2_res, g3_res, g4_res):
        for item in bucket:
            assert item is not None
            saved_arrays.update(item[1])

    raw = {
        "experiment": "R-X17",
        "mode": mode,
        "params_ref": {
            "R_batch": params.R_batch,
            "T_end": params.T_end,
            "T_reaw": params.T_reaw,
            "k_reaw_floor": params.k_reaw_floor,
            "T_wave_on": params.T_wave_on,
            "T_lock_end": params.T_lock_end,
            "T_win_open_end": params.T_win_open_end,
            "T_gate_open_start": params.T_gate_open_start,
            "T_gate_open_end": params.T_gate_open_end,
            "T_kw_start": params.T_kw_start,
            "T_kw_span": params.T_kw_span,
            "T_auto": params.t_auto(),
            "w_site_budget": params.w_site_budget,
            "r_wave": params.r_wave,
            "k0_wave": params.k0_wave,
            "eta_Om_global": params.eta_Om_global,
            "local_mob_coeff": params.local_mob_coeff,
            "dt_30": params.dt_for(30),
            "dt_42": params.dt_for(42),
            "eta_u_30": params.eta_u_for(30),
            "eta_u_42": params.eta_u_for(42),
            "eta_l_30": params.eta_l_for(30),
            "eta_l_42": params.eta_l_for(42),
            "eta_b_30": params.eta_b_for(30),
            "eta_b_42": params.eta_b_for(42),
        },
        "gate1": {"frechet": frechet, "gauge": gauge, "z30": g1_z30_rows, "z42": g1_z42_rows},
        "gate2": [x[0] for x in g2_res if x is not None],
        "gate3": [x[0] for x in g3_res if x is not None],
        "gate4": [x[0] for x in g4_res if x is not None],
    }
    return raw, saved_arrays


def _write_artifacts(
    out_dir: Path,
    raw: Dict[str, Any],
    verdict: Dict[str, Any],
    summary: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    pin_commit: str,
    bundle_per_file: Dict[str, str],
    bundle_sha256: str,
    telemetry: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_raw = out_dir / "raw_results.json"
    p_ver = out_dir / "verdict.json"
    p_sum = out_dir / "summary.json"
    p_npz = out_dir / "raw_arrays.npz"
    p_man = out_dir / "manifest.json"
    p_rec = out_dir / "receipts.sha256"

    p_raw.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    p_ver.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    p_sum.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_deterministic_npz(p_npz, arrays)

    det_hashes = {
        "raw_results.json": _sha256_file(p_raw),
        "verdict.json": _sha256_file(p_ver),
        "summary.json": _sha256_file(p_sum),
        "raw_arrays.npz": _sha256_file(p_npz),
    }
    manifest = {
        "experiment": "R-X17",
        "mode": raw["mode"],
        "execution_pin_commit": pin_commit,
        "pre_run_bundle_sha256": bundle_sha256,
        "bundle_files_sha256": bundle_per_file,
        "production_seed_count": len(ALL_PRODUCTION_SEEDS),
        "deterministic_artifacts_sha256": det_hashes,
    }
    p_man.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    det_hashes["manifest.json"] = _sha256_file(p_man)

    lines = [f"{det_hashes[k]}  {k}" for k in ("raw_results.json", "verdict.json", "summary.json", "raw_arrays.npz", "manifest.json")]
    p_rec.write_text("\n".join(lines) + "\n")

    if telemetry is not None:
        (out_dir / "runtime_telemetry.json").write_text(json.dumps(telemetry, indent=2, sort_keys=True) + "\n")
    return det_hashes


def verify_replay_pin(arch_manifest: Dict[str, Any], repo_root: Path = REPO_ROOT) -> Tuple[str, Dict[str, str], str]:
    head, clean = _git_status(repo_root)
    if not clean:
        raise RuntimeError("Replay refused: dirty working tree. Check out clean PIN or ARCHIVE commit.")
    pin_commit = arch_manifest["execution_pin_commit"]
    rc = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", "--is-ancestor", pin_commit, head],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).returncode
    if rc != 0:
        raise RuntimeError(f"Replay refused: archived PIN {pin_commit} is not an ancestor of HEAD {head}")
    diff_out = subprocess.check_output(
        ["git", "-C", str(repo_root), "diff", pin_commit, head, "--", *BUNDLE_FILES]
    ).decode().strip()
    if diff_out:
        raise RuntimeError("Replay refused: bundle files differ between archived PIN and HEAD")
    per_file, b_sha = compute_bundle_digests(repo_root)
    if b_sha != arch_manifest["pre_run_bundle_sha256"]:
        raise RuntimeError(f"Replay refused: bundle SHA mismatch {b_sha} != {arch_manifest['pre_run_bundle_sha256']}")
    return pin_commit, per_file, b_sha


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment R-X17: The Adiabatic One-Wave Bridge")
    ap.add_argument("--mode", choices=("dev", "production", "replay"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    params = AdiabaticOneWaveParams()

    if args.mode == "dev":
        out_dir = args.out if args.out is not None else Path(tempfile.mkdtemp(prefix="rx17_dev_"))
        head, _ = _git_status(REPO_ROOT)
        per_file, b_sha = compute_bundle_digests(REPO_ROOT)
        raw, arrays = _run_suite("dev", args.workers, params)
        verdict, summary = evaluate_all_gates(raw)
        wall = time.time() - t0
        _write_artifacts(
            out_dir, raw, verdict, summary, arrays, head, per_file, b_sha,
            telemetry={"wall_seconds": round(wall, 3), "python": sys.version.split()[0]},
        )
        print(
            f"DEV SMOKE COMPLETE in {wall:.1f}s -> {out_dir} | "
            f"gates={verdict['n_gates_passed']}/{verdict['n_gates_total']} | "
            f"checks={verdict['n_checks_passed']}/{verdict['n_checks_total']}"
        )
        for i in range(1, 5):
            g = verdict["gates"][f"gate{i}"]
            print(f"  Gate {i}: {'PASS' if g['pass'] else 'FAIL'} ({sum(g['checks'].values())}/{len(g['checks'])})")
        return

    if args.mode == "production":
        head, clean = _git_status(REPO_ROOT)
        if not clean:
            raise RuntimeError("Production run refused on dirty working tree. Lock clean PIN commit first.")
        per_file, b_sha = compute_bundle_digests(REPO_ROOT)
        out_dir = args.out if args.out is not None else RESULTS_DIR
        raw, arrays = _run_suite("production", args.workers, params)
        verdict, summary = evaluate_all_gates(raw)
        wall = time.time() - t0
        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        _write_artifacts(
            out_dir, raw, verdict, summary, arrays, head, per_file, b_sha,
            telemetry={
                "wall_seconds": round(wall, 3),
                "ru_maxrss_native": rss,
                "python": sys.version.split()[0],
                "platform": sys.platform,
            },
        )
        print(
            f"PRODUCTION COMPLETE in {wall:.1f}s | overall_pass={verdict['overall_pass']} "
            f"({verdict['n_gates_passed']}/{verdict['n_gates_total']} gates, "
            f"{verdict['n_checks_passed']}/{verdict['n_checks_total']} checks) | "
            f"pin={head[:12]} | bundle={b_sha[:12]}"
        )
        for i in range(1, 5):
            g = verdict["gates"][f"gate{i}"]
            print(f"  Gate {i}: {'PASS' if g['pass'] else 'FAIL'} ({sum(g['checks'].values())}/{len(g['checks'])})")
        return

    if args.mode == "replay":
        arch_dir = args.out if args.out is not None else RESULTS_DIR
        arch_manifest = json.loads((arch_dir / "manifest.json").read_text())
        pin_commit, per_file, b_sha = verify_replay_pin(arch_manifest, REPO_ROOT)
        raw, arrays = _run_suite("production", args.workers, params)
        verdict, summary = evaluate_all_gates(raw)
        with tempfile.TemporaryDirectory(prefix="rx17_replay_") as tmp:
            tmp_dir = Path(tmp)
            _write_artifacts(tmp_dir, raw, verdict, summary, arrays, pin_commit, per_file, b_sha, telemetry=None)
            mismatches = []
            for fname in ("raw_results.json", "verdict.json", "summary.json", "raw_arrays.npz", "manifest.json", "receipts.sha256"):
                b_arch = (arch_dir / fname).read_bytes()
                b_rep = (tmp_dir / fname).read_bytes()
                if b_arch != b_rep:
                    mismatches.append((fname, _sha256_bytes(b_arch), _sha256_bytes(b_rep)))
            if mismatches:
                raise RuntimeError(f"REPLAY MISMATCH: {mismatches}")
        wall = time.time() - t0
        print(
            f"REPLAY PASS (100% BIT-EXACT across all artifacts) in {wall:.1f}s | "
            f"pin={pin_commit[:12]} | bundle={b_sha[:12]}"
        )


if __name__ == "__main__":
    main()
