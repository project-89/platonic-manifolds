"""Clean confirmatory runner & bit-exact deterministic replay harness for Experiment R-J1 Panel 1."""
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

from experiments.geometry_of_number.blind_wave_demix.physics import (
    ZeroClampBridgeParams,
    demodulate_and_grad,
    eval_total_F,
    fit_wave_fixed_state,
    make_init_bundle,
    run_blind_demix,
    run_zero_clamp_bridge,
    skew_eigh_batch,
    verify_frechet_gradients,
    verify_mirror_and_galois_laws,
)
from experiments.geometry_of_number.blind_wave_demix.score import evaluate_all_gates
from experiments.geometry_of_number.blind_wave_demix.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    GATE1_Z30_SEEDS,
    GATE1_Z42_SEEDS,
    GATE2_Z30_NOCLAMP_35_SEEDS,
    GATE3_Z30_GALOIS11_DEMIX_SEEDS,
    GATE4_Z30_MIRROR_DEMIX_SEEDS,
    assert_disjoint_splits,
    make_disjoint_z30_world,
    make_disjoint_z42_world,
    make_rival_map,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import degree_scaled_gd

RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "blind_wave_demix"

# Every code, protocol, replay, test, Lean proof, and imported local dependency file
BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/blind_wave_demix/PROTOCOL.md",
    "experiments/geometry_of_number/blind_wave_demix/REPLAY.md",
    "experiments/geometry_of_number/blind_wave_demix/__init__.py",
    "experiments/geometry_of_number/blind_wave_demix/worlds.py",
    "experiments/geometry_of_number/blind_wave_demix/physics.py",
    "experiments/geometry_of_number/blind_wave_demix/score.py",
    "experiments/geometry_of_number/blind_wave_demix/run.py",
    "experiments/geometry_of_number/blind_wave_demix/test_blind_wave_demix.py",
    "experiments/geometry_of_number/blind_wave_demix_proof/BlindWaveDemix.lean",
    "experiments/geometry_of_number/blind_wave_demix_proof/README.md",
    "experiments/geometry_of_number/blind_wave_demix_proof/check.py",
    "experiments/geometry_of_number/blind_wave_demix_proof/receipt.json",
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
    digest = hashlib.sha256(f"RJ1:{gate}:{seed}:{tag}".encode("utf-8")).digest()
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


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return float(wins / max(1, len(pos) * len(neg)))


def _cliff_margin(scores: np.ndarray, labels: np.ndarray) -> float:
    """Normalized physical separation margin: (min(P0) - max(P1)) / max(1e-12, max(sc) - min(sc))."""
    p0 = scores[labels == 1]
    p1 = scores[labels == 0]
    span = float(np.max(scores) - np.min(scores))
    if span <= 1e-12:
        return 0.0
    return float((np.min(p0) - np.max(p1)) / span)


def _eval_wave_translation_subset(
    x_all: np.ndarray,
    Q_all: np.ndarray,
    beam_x: np.ndarray,
    beam_Q: np.ndarray,
    Omega: np.ndarray,
    held_sites: np.ndarray,
) -> Dict[str, float]:
    """Strictly out-of-sample held-site translation using a beam formed ONLY from (beam_x, beam_Q)."""
    ev, V = skew_eigh_batch(Omega[None, :, :])
    ev, V = ev[0], V[0]
    Vh = V.conj().T
    U_beam = ((np.exp(-1j * beam_x[:, None] * ev[None, :]) * (beam_Q @ V.conj())) @ V.T).real
    q_sum = np.sum(U_beam, axis=0)
    nrm = float(np.linalg.norm(q_sum))
    x2q_ok = 0
    q2x_ok = 0
    x2q_cos = 0.0
    if nrm > 1e-12:
        q_beam = q_sum / nrm
        ph_pos = np.exp(1j * x_all[:, None] * ev[None, :])
        psi_all = ((ph_pos * (Vh @ q_beam)[None, :]) @ V.T).real
        for idx in held_sites:
            i = int(idx)
            q_pred = psi_all[i]
            x2q_cos += float(np.dot(Q_all[i], q_pred))
            if _unique_argmax(Q_all @ q_pred) == i:
                x2q_ok += 1
            if _unique_argmax(psi_all @ Q_all[i]) == i:
                q2x_ok += 1
    n_h = max(1, len(held_sites))
    x2q_h = x2q_ok / n_h
    q2x_h = q2x_ok / n_h
    return {
        "x2q_held": float(x2q_h),
        "q2x_held": float(q2x_h),
        "held_trans": float(0.5 * (x2q_h + q2x_h)),
        "x2q_held_cos": float(x2q_cos / n_h),
    }


def _eval_wr(K: np.ndarray, is_lie: np.ndarray) -> float:
    t_mask = ~np.asarray(is_lie, dtype=bool)
    l_mask = np.asarray(is_lie, dtype=bool)
    if not np.any(l_mask):
        return 0.0
    return float(np.mean(K[l_mask]) / max(float(np.mean(K[t_mask])), 1e-12))


def _eval_bridge_metrics(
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

    tr_idx = np.flatnonzero(np.asarray(wave_train_mask, dtype=bool))
    tr = _eval_wave_translation_subset(x, Q, x[tr_idx], Q[tr_idx], Omega, wave_held_sites)

    return {
        "arch_held": float(arch_held),
        "fin_held": float(fin_held),
        "fin_cos": float(fin_cos),
        "ord": float(ord_acc),
        "lam_err": float(lam_err),
        "med_ae": float(best_med),
        "mae": float(best_mae),
        "wr_ar": _eval_wr(res["K_ar"], ar_is_lie),
        "wr_fi": _eval_wr(res["K_fi"], fi_is_lie),
        "c_wave": float(res["mean_c_wave"]),
        "K_wave": float(res["mean_K_wave"]),
        **tr,
    }


def _state_diff_norm(r1: Dict[str, Any], r2: Dict[str, Any], keys: Tuple[str, ...] = STATE_KEYS) -> float:
    return float(math.sqrt(sum(float(np.sum((r1[f"{k}_all"] - r2[f"{k}_all"]) ** 2)) for k in keys)))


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
    rng = np.random.default_rng(20261221)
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


def _measure_variational_env_grad() -> Dict[str, float]:
    """Central FD check of the exact active-window variational env_{ij}*(K_{ij}c_{ij} - Phi_r(K_{ij}))
    x-gradient with NON-UNIFORM symmetric K_wave during adiabatic RG widening (t = 66.0), probing:
      1. d_train : training-only centered dilation direction
      2. d_held  : held-only direction
      3. d_shape : training-only shape-deforming direction orthogonal to BOTH translation and dilation
                   (strictly sensitive to the maintenance term Phi_r(K) inside val_w = K*c - Phi_r(K)!)"""
    w = make_disjoint_z30_world(DEV_SEEDS[0], 0.25, 0.25)
    params = ZeroClampBridgeParams(R_batch=1)
    rng = np.random.default_rng(20261222)
    ib = make_init_bundle(rng, 1, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    kw_rand = rng.uniform(0.2, 1.8, size=(1, w.W, w.W))
    kw_sym = 0.5 * (kw_rand + np.swapaxes(kw_rand, 1, 2))
    np.fill_diagonal(kw_sym[0], params.k0_wave)
    ib["K_wave"] = kw_sym

    t_win = 66.0
    dt_small = 1e-8
    res0 = run_zero_clamp_bridge(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave", init_bundle=ib,
        start_time=t_win, n_steps=1, dt_override=dt_small, wave_site_mask=w.wave_train_mask,
    )
    gx_est = (res0["x_all"] - ib["x"]) / (dt_small * params.eta_u_for(w.W))

    tr_idx = np.flatnonzero(w.wave_train_mask)
    mu_tr = np.mean(ib["x"][:, tr_idx], axis=1, keepdims=True)
    d_train = (ib["x"] - mu_tr) * w.wave_train_mask.astype(np.float64)[None, :]
    d_train /= np.linalg.norm(d_train)
    d_held = np.zeros_like(ib["x"])
    d_held[:, w.wave_held_sites] = rng.normal(0.0, 1.0, size=(1, len(w.wave_held_sites)))
    d_held /= np.linalg.norm(d_held)
    # Shape-deforming training-only perturbation orthogonal to both translation (1_tr) and dilation (d_train)
    d_shape = np.zeros_like(ib["x"])
    v_tr = rng.normal(0.0, 1.0, size=len(tr_idx))
    v_tr -= np.mean(v_tr)
    u_dil = d_train[0, tr_idx]
    v_tr -= float(np.dot(v_tr, u_dil)) * u_dil
    v_tr /= np.linalg.norm(v_tr)
    d_shape[0, tr_idx] = v_tr

    gd_f = degree_scaled_gd(w.W, len(w.fi_edges), params.r, params.alpha_eq)
    sig_t = params.sigma_cold_for(w.W)
    u_rg = 0.5 * (1.0 - math.cos(math.pi * (t_win - 62.0) / 12.0))
    m_rg = float(w.W) ** u_rg
    wg = 0.05 + 0.95 * (0.5 * (1.0 - math.cos(math.pi * (t_win - 62.0) / 16.0)))
    eps = 1e-6
    errs = []
    for direction in (d_train, d_held, d_shape):
        Fp, _, _, _ = eval_total_F(
            ib["x"] + eps * direction, ib["y"], ib["lam"], ib["bt"], ib["Q"], ib["R"], ib["Omega"],
            ib["K_ar"], ib["K_fi"], ib["K_wave"], w.ar_edges, w.fi_edges, w.M_fi, params,
            sig_t, gd_f, wg, 1.0, None, m_rg, w.wave_train_mask,
        )
        Fm, _, _, _ = eval_total_F(
            ib["x"] - eps * direction, ib["y"], ib["lam"], ib["bt"], ib["Q"], ib["R"], ib["Omega"],
            ib["K_ar"], ib["K_fi"], ib["K_wave"], w.ar_edges, w.fi_edges, w.M_fi, params,
            sig_t, gd_f, wg, 1.0, None, m_rg, w.wave_train_mask,
        )
        fd = float((Fp[0] - Fm[0]) / (2.0 * eps))
        an = float(np.sum(gx_est * direction))
        errs.append(float(abs(fd - an) / max(1.0, abs(an))))
    return {"err_train_dir": errs[0], "err_held_dir": errs[1], "err_shape_dir": errs[2]}


def _build_panel_c_problem(
    x_dec: np.ndarray,
    Q_dec: np.ndarray,
    w,
    clash: str,
    params: ZeroClampBridgeParams,
    split_seed: int,
    mix_seed: int,
) -> Dict[str, Any]:
    """Build a strictly pre-determined, rival-invariant, hole-free Panel C partition (ZERO dependence on x_dec!):
      1. Choose a contiguous hole-free S_seed=7 block in canonical order (mapped via w.perm -> anonymous site IDs).
      2. Both 'galois11' (11n+5 mod 30) and 'mirror' (31-n) are exact fixed-point-free involutions partitioning
         Z_30 into 15 disjoint 2-cycles, leaving >= 8 intact 2-cycles strictly disjoint from seed_sites.
      3. Sample 3 random disjoint intact 2-cycles (6 sites) strictly outside seed_sites as held_sites:
           - seed_sites is 100% hole-free contiguous (zero dx=2 gaps in Phase 1),
           - rmap[held] == held => rmap[train] intersect held == empty (ZERO held Q-vectors on EITHER branch!),
           - zero periodic comb aliasing, zero dependence of split on x_dec!"""
    if clash not in ("galois11", "mirror"):
        raise ValueError(f"Panel C involution split requires 'galois11' or 'mirror', got {clash}")
    rmap = make_rival_map(w, clash)
    rng_s = np.random.default_rng(split_seed)
    S_seed = int(params.S_seed)

    # 1. Contiguous hole-free S_seed=7 seed block in canonical order (mapped via w.perm)
    st = int(rng_s.integers(0, w.W - S_seed + 1))
    seed_sites = np.array([int(w.perm[st + j]) for j in range(S_seed)], dtype=np.int64)
    seed_set = set(int(s) for s in seed_sites)

    # 2. All intact 2-cycles of the rival involution strictly disjoint from seed_sites (>= 8 guaranteed on Z_30!)
    intact_pairs = []
    seen = set()
    for s in range(w.W):
        if s in seen:
            continue
        r = int(rmap[s])
        seen.add(s)
        seen.add(r)
        if s not in seed_set and r not in seed_set:
            intact_pairs.append((min(s, r), max(s, r)))
    intact_pairs.sort()
    if len(intact_pairs) < 3:
        raise RuntimeError(f"Insufficient intact rival 2-cycles outside seed ({len(intact_pairs)})")
    chosen_pair_idx = rng_s.choice(len(intact_pairs), size=3, replace=False)
    held_list = []
    for idx_p in chosen_pair_idx:
        a_s, b_s = intact_pairs[int(idx_p)]
        held_list.extend([a_s, b_s])
    held_sites = np.sort(np.array(held_list, dtype=np.int64))

    held_set = set(int(s) for s in held_sites)
    tr_idx = np.array([int(s) for s in range(w.W) if int(s) not in held_set], dtype=np.int64)
    tr_set = set(int(s) for s in tr_idx)

    # Hard rival-invariance & zero-held-exposure invariants
    if {int(rmap[h]) for h in held_sites} != held_set:
        raise RuntimeError(f"Held set is not {clash}-invariant")
    if {int(rmap[s]) for s in tr_idx} != tr_set:
        raise RuntimeError(f"Training set is not {clash}-invariant")
    if {int(rmap[s]) for s in tr_idx}.intersection(held_set):
        raise RuntimeError("Held vector exposure detected through rival permutation")

    new_sites = np.array([int(s) for s in tr_idx if int(s) not in seed_set], dtype=np.int64)
    if len(seed_set) != S_seed or len(held_set) != 6 or len(new_sites) != (w.W - S_seed - 6):
        raise RuntimeError("Invalid Panel C site partition")
    if seed_set.intersection(held_set) or seed_set.intersection(set(int(s) for s in new_sites)):
        raise RuntimeError("Overlapping Panel C site partition")

    rng_mix = np.random.default_rng(mix_seed)
    n_tr = len(tr_idx)
    x_cand = np.zeros(2 * n_tr, dtype=np.float64)
    Q_cand = np.zeros((2 * n_tr, w.D_compact), dtype=np.float64)
    is_p0 = np.zeros(2 * n_tr, dtype=np.int64)
    slot_p0 = np.zeros(n_tr, dtype=np.int64)
    is_new_cand = np.zeros(2 * n_tr, dtype=bool)
    new_k_mask = np.zeros(n_tr, dtype=bool)
    cand_q_site_ids = np.zeros(2 * n_tr, dtype=np.int64)
    for k, site in enumerate(tr_idx):
        site_i = int(site)
        flip = int(rng_mix.integers(0, 2))
        slot_p0[k] = flip
        rs = int(rmap[site_i])
        x_cand[2 * k] = x_cand[2 * k + 1] = x_dec[site_i]
        if site_i not in seed_set:
            is_new_cand[2 * k] = is_new_cand[2 * k + 1] = True
            new_k_mask[k] = True
        if flip == 0:
            Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k] = Q_dec[site_i], Q_dec[rs], 1
            cand_q_site_ids[2 * k], cand_q_site_ids[2 * k + 1] = site_i, rs
        else:
            Q_cand[2 * k], Q_cand[2 * k + 1], is_p0[2 * k + 1] = Q_dec[rs], Q_dec[site_i], 1
            cand_q_site_ids[2 * k], cand_q_site_ids[2 * k + 1] = rs, site_i

    if set(int(s) for s in cand_q_site_ids).intersection(held_set):
        raise RuntimeError("Held Q-vector leaked into Phase-2 candidates")

    sx_full = float(np.maximum(np.std(x_dec[tr_idx]), 1e-3))
    return {
        "seed_sites": seed_sites,
        "held_sites": held_sites,
        "tr_idx": tr_idx,
        "new_sites": new_sites,
        "x_cand": x_cand,
        "Q_cand": Q_cand,
        "cand_q_site_ids": cand_q_site_ids,
        "is_p0": is_p0,
        "slot_p0": slot_p0,
        "is_new_cand": is_new_cand,
        "new_k_mask": new_k_mask,
        "sx_full": sx_full,
    }


def _eval_demix_arm(
    scores: np.ndarray,
    Omega: np.ndarray,
    x_dec: np.ndarray,
    Q_dec: np.ndarray,
    prob: Dict[str, Any],
    use_seed_beam_only: bool = False,
) -> Dict[str, float]:
    """Tie-safe evaluation of new_auc, new_pa, exact_pa, strict unique Tier-1 cliff, cliff_margin, and held_trans."""
    sc = np.asarray(scores, dtype=np.float64)
    is_p0 = prob["is_p0"]
    is_new_cand = prob["is_new_cand"]
    slot_p0 = prob["slot_p0"]
    new_k_mask = prob["new_k_mask"]
    tr_idx = prob["tr_idx"]
    Q_cand = prob["Q_cand"]
    n_tr = len(tr_idx)

    new_auc = _auroc(sc[is_new_cand], is_p0[is_new_cand])
    cliff_margin = _cliff_margin(sc[is_new_cand], is_p0[is_new_cand])

    picks = np.full(n_tr, -1, dtype=np.int64)
    for k in range(n_tr):
        diff_k = float(sc[2 * k] - sc[2 * k + 1])
        if diff_k > 1e-12:
            picks[k] = 0
        elif diff_k < -1e-12:
            picks[k] = 1
    new_pa = float(np.mean(picks[new_k_mask] == slot_p0[new_k_mask]))
    exact_pa = 1.0 if bool(np.all(picks[new_k_mask] == slot_p0[new_k_mask])) else 0.0

    # Strict unique largest adjacent gap (Tier-1 physical cliff, zero tie ambiguity)
    ord_all = np.argsort(sc)[::-1]
    sc_s = sc[ord_all]
    gaps = sc_s[:-1] - sc_s[1:]
    gap_order = np.argsort(gaps)
    best_gap_idx = int(gap_order[-1])
    unique_gap = bool(len(gaps) <= 1 or float(gaps[best_gap_idx] - gaps[int(gap_order[-2])]) > 1e-12)
    cut = best_gap_idx + 1
    t1_cliff = 1.0 if (unique_gap and cut == n_tr and bool(np.all(is_p0[ord_all[:cut]] == 1))) else 0.0

    if use_seed_beam_only:
        seed_sites = prob["seed_sites"]
        ht = _eval_wave_translation_subset(x_dec, Q_dec, x_dec[seed_sites], Q_dec[seed_sites], Omega, prob["held_sites"])["held_trans"]
    else:
        valid_beam = picks >= 0
        if np.any(valid_beam):
            beam_x = x_dec[tr_idx[valid_beam]]
            beam_Q = np.array([Q_cand[2 * k + int(picks[k])] for k in range(n_tr) if valid_beam[k]], dtype=np.float64)
            ht = _eval_wave_translation_subset(x_dec, Q_dec, beam_x, beam_Q, Omega, prob["held_sites"])["held_trans"]
        else:
            ht = 0.0

    return {
        "new_auc": float(new_auc),
        "new_pa": float(new_pa),
        "exact_pa": float(exact_pa),
        "t1_cliff": float(t1_cliff),
        "cliff_margin": float(cliff_margin),
        "held_trans": float(ht),
    }


def _worker_gate1_bridge(args: Tuple[str, int, ZeroClampBridgeParams]) -> Dict[str, Any]:
    kind, seed, params = args
    w = make_disjoint_z30_world(seed, 0.25, 0.25) if kind == "z30" else make_disjoint_z42_world(seed, 0.25, 0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, f"g1_{kind}", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)

    res = run_zero_clamp_bridge(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave", init_bundle=ib, record_audit=True,
        wave_site_mask=w.wave_train_mask,
    )

    # 1. Bit-exact .npz snapshot/restore parity across all 10 state tensors + F
    snap = _roundtrip_npz({k: res[f"{k}_all"] for k in STATE_KEYS})
    t_fin = params.steps_for(w.W) * params.dt_for(w.W)
    rest = run_zero_clamp_bridge(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave", init_bundle=snap,
        start_time=t_fin, n_steps=0, wave_site_mask=w.wave_train_mask,
    )
    restore_state_diff = float(max(np.max(np.abs(rest[f"{k}_all"] - res[f"{k}_all"])) for k in STATE_KEYS))
    restore_F_diff = float(np.max(np.abs(rest["F_all"] - res["F_all"])))

    # 2. FULL autonomous-window [82.0, 102.0] dt -> dt/2 -> dt/4 RK2 convergence
    dt0 = params.dt_for(w.W)
    t_auto = params.t_auto()
    n_auto_base = int(round((params.T_end - t_auto) / dt0))
    b_snap = res["auto_start_snap_best"]
    r_c = run_zero_clamp_bridge(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave", init_bundle=b_snap,
        start_time=t_auto, n_steps=n_auto_base, dt_override=dt0, wave_site_mask=w.wave_train_mask,
    )
    r_f = run_zero_clamp_bridge(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave", init_bundle=b_snap,
        start_time=t_auto, n_steps=2 * n_auto_base, dt_override=0.5 * dt0, wave_site_mask=w.wave_train_mask,
    )
    r_u = run_zero_clamp_bridge(
        w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
        params, mode="one_wave", init_bundle=b_snap,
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
    tr_idx = np.flatnonzero(w.wave_train_mask)
    def _wave_held_preds(x_v, Q_v, Om_v):
        ev, V = skew_eigh_batch(Om_v[None, :, :])
        ev, V = ev[0], V[0]
        Vh = V.conj().T
        U = ((np.exp(-1j * x_v[tr_idx][:, None] * ev[None, :]) * (Q_v[tr_idx] @ V.conj())) @ V.T).real
        q_sum = np.sum(U, axis=0)
        nrm = float(np.linalg.norm(q_sum))
        if nrm <= 1e-12:
            return [-1] * (2 * len(w.wave_held_sites))
        psi = ((np.exp(1j * x_v[:, None] * ev[None, :]) * (Vh @ (q_sum / nrm))[None, :]) @ V.T).real
        preds = []
        for idx in w.wave_held_sites:
            i = int(idx)
            preds.append(_unique_argmax(Q_v @ psi[i]))
            preds.append(_unique_argmax(psi @ Q_v[i]))
        return preds
    for p1, p2 in zip(_wave_held_preds(r_c["x"], r_c["Q"], r_c["Omega"]), _wave_held_preds(r_f["x"], r_f["Q"], r_f["Omega"])):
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


def _worker_gate1_demix(args: Tuple[int, ZeroClampBridgeParams]) -> Dict[str, Any]:
    """Autonomous Lyapunov & full-[28, 38] RK2 convergence audit of the Phase-2 blind de-mixing ODE."""
    seed, params = args
    w = make_disjoint_z30_world(seed, 0.15, 0.15)
    ib = make_init_bundle(np.random.default_rng(_sub_seed(seed, "g1_demix", "init")), params.baseline_R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    r_dec = run_zero_clamp_bridge(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="decoupled", init_bundle=ib)
    prob = _build_panel_c_problem(
        r_dec["x"], r_dec["Q"], w, "mirror", params,
        _sub_seed(seed, "g1_demix", "split"), _sub_seed(seed, "g1_demix", "mix"),
    )
    p1 = fit_wave_fixed_state(
        r_dec["x"][prob["seed_sites"]], r_dec["Q"][prob["seed_sites"]],
        w.D_compact, w.W, params, np.random.default_rng(_sub_seed(seed, "g1_demix", "p1")),
        sx_ref=None,
    )
    res = run_blind_demix(
        prob["x_cand"], prob["Q_cand"], p1["Omega"], prob["sx_full"], w.D_compact, w.W,
        params, mode="live_single", rng=np.random.default_rng(_sub_seed(seed, "g1_demix", "p2")),
        record_audit=True,
    )

    dt0 = params.dt_for(w.W)
    t_auto = float(params.demix_T_blend_end)
    n_auto = int(round((params.demix_T_end - t_auto) / dt0))
    b_snap = res["auto_start_snap_best"]
    r_c = run_blind_demix(
        prob["x_cand"], prob["Q_cand"], p1["Omega"], prob["sx_full"], w.D_compact, w.W,
        params, mode="live_single", rng=np.random.default_rng(0),
        init_override=b_snap, start_time=t_auto, n_steps_override=n_auto, dt_override=dt0,
    )
    r_f = run_blind_demix(
        prob["x_cand"], prob["Q_cand"], p1["Omega"], prob["sx_full"], w.D_compact, w.W,
        params, mode="live_single", rng=np.random.default_rng(0),
        init_override=b_snap, start_time=t_auto, n_steps_override=2 * n_auto, dt_override=0.5 * dt0,
    )
    r_u = run_blind_demix(
        prob["x_cand"], prob["Q_cand"], p1["Omega"], prob["sx_full"], w.D_compact, w.W,
        params, mode="live_single", rng=np.random.default_rng(0),
        init_override=b_snap, start_time=t_auto, n_steps_override=4 * n_auto, dt_override=0.25 * dt0,
    )
    err_cf = _state_diff_norm(r_c, r_f, keys=("Omega", "K_wave"))
    err_fu = _state_diff_norm(r_f, r_u, keys=("Omega", "K_wave"))
    return {
        "seed": w.seed,
        "W": w.W,
        "dt": dt0,
        **res["audit"],
        "refine_err_cf": err_cf,
        "refine_err_fu": err_fu,
        "refine_ratio": float(err_fu / max(err_cf, 1e-15)),
    }


def _worker_gate2(args: Tuple[int, ZeroClampBridgeParams, bool]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    seed, params, save_arr = args
    w = make_disjoint_z30_world(seed, frac_lie_ar=0.35, frac_lie_fi=0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, "g2", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    shuf_seed = _sub_seed(seed, "g2", "shuf")

    row: Dict[str, Any] = {"seed": seed, "W": w.W, "D_compact": w.D_compact}
    arrs: Dict[str, np.ndarray] = {}
    dec_res: Optional[Dict[str, Any]] = None
    for mode, pfx in (("decoupled", "decoupled"), ("one_wave", "one_wave"), ("shuffled", "shuffled")):
        res = run_zero_clamp_bridge(
            w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges,
            params, mode=mode, seed=shuf_seed, init_bundle=ib,
            wave_site_mask=w.wave_train_mask,
        )
        if mode == "decoupled":
            dec_res = res
        m = _eval_bridge_metrics(
            w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held,
            w.ar_is_lie, w.fi_is_lie, res, w.wave_train_mask, w.wave_held_sites,
        )
        for k, v in m.items():
            row[f"{pfx}_{k}"] = v
        if save_arr:
            arrs[f"g2_{pfx}_x"] = res["x"]
            arrs[f"g2_{pfx}_Q"] = res["Q"]
            arrs[f"g2_{pfx}_Omega"] = res["Omega"]
            arrs[f"g2_{pfx}_K_wave"] = res["K_wave"]
            arrs[f"g2_{pfx}_lam"] = res["lam"]

    # Post-hoc wave-fit control on settled decoupled (x, Q) — ZERO co-evolution!
    assert dec_res is not None
    tr_idx = np.flatnonzero(w.wave_train_mask)
    sx_dec = float(np.maximum(np.std(dec_res["x"][tr_idx]), 1e-3))
    ph = fit_wave_fixed_state(
        dec_res["x"][tr_idx], dec_res["Q"][tr_idx], w.D_compact, w.W,
        params, np.random.default_rng(_sub_seed(seed, "g2", "post_hoc")),
        sx_ref=sx_dec, R_b=params.R_batch, T_end=30.0,
    )
    ph_tr = _eval_wave_translation_subset(
        dec_res["x"], dec_res["Q"], dec_res["x"][tr_idx], dec_res["Q"][tr_idx], ph["Omega"], w.wave_held_sites
    )
    row["post_hoc_c_wave"] = float(ph["mean_c"])
    row["post_hoc_lam_err"] = float(row["decoupled_lam_err"])
    row["post_hoc_med_ae"] = float(row["decoupled_med_ae"])
    for k, v in ph_tr.items():
        row[f"post_hoc_{k}"] = float(v)
    if save_arr:
        arrs["g2_post_hoc_Omega"] = ph["Omega"]
        arrs["g2_perm"] = w.perm
        arrs["g2_wave_held_sites"] = w.wave_held_sites
    return row, arrs


def _worker_demix(args: Tuple[str, str, int, ZeroClampBridgeParams, bool]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    gate_tag, clash, seed, params, save_arr = args
    w = make_disjoint_z30_world(seed, frac_lie_ar=0.15, frac_lie_fi=0.15)
    ib = make_init_bundle(np.random.default_rng(_sub_seed(seed, gate_tag, "init")), params.baseline_R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    r_dec = run_zero_clamp_bridge(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="decoupled", init_bundle=ib)
    m_dec = _eval_bridge_metrics(
        w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held,
        w.ar_is_lie, w.fi_is_lie, r_dec, w.wave_train_mask, w.wave_held_sites,
    )

    prob = _build_panel_c_problem(
        r_dec["x"], r_dec["Q"], w, clash, params,
        _sub_seed(seed, gate_tag, "split"), _sub_seed(seed, gate_tag, "mix"),
    )
    p1 = fit_wave_fixed_state(
        r_dec["x"][prob["seed_sites"]], r_dec["Q"][prob["seed_sites"]],
        w.D_compact, w.W, params, np.random.default_rng(_sub_seed(seed, gate_tag, "p1")),
        sx_ref=None,
    )
    Omega_1 = p1["Omega"]

    row: Dict[str, Any] = {
        "seed": seed,
        "W": w.W,
        "D_compact": w.D_compact,
        "clash": clash,
        "dec_arch_held": float(m_dec["arch_held"]),
        "dec_fin_held": float(m_dec["fin_held"]),
        "dec_med_ae": float(m_dec["med_ae"]),
        "phase1_c_seed": float(p1["mean_c"]),
    }

    # Evaluate seed_only directly on unseen clash candidates AND held_sites
    ev_s, V_s = skew_eigh_batch(Omega_1[None, :, :])
    ev_s, V_s = ev_s[0], V_s[0]
    seed_sites = prob["seed_sites"]
    U_s = ((np.exp(-1j * r_dec["x"][seed_sites][:, None] * ev_s[None, :]) * (r_dec["Q"][seed_sites] @ V_s.conj())) @ V_s.T).real
    q_beam_s = np.sum(U_s, axis=0)
    q_beam_s = q_beam_s / max(1e-12, float(np.linalg.norm(q_beam_s)))
    psi_cand_s = ((np.exp(1j * prob["x_cand"][:, None] * ev_s[None, :]) * (V_s.conj().T @ q_beam_s)[None, :]) @ V_s.T).real
    sc_so = np.sum(prob["Q_cand"] * psi_cand_s, axis=1)
    m_so = _eval_demix_arm(sc_so, Omega_1, r_dec["x"], r_dec["Q"], prob, use_seed_beam_only=True)
    for k, v in m_so.items():
        row[f"seed_only_{k}"] = v

    arrs: Dict[str, np.ndarray] = {}
    p2_seed = _sub_seed(seed, gate_tag, "p2")
    for mode in ("live_single", "live_pool", "discrete_pool", "frozen"):
        res = run_blind_demix(
            prob["x_cand"], prob["Q_cand"], Omega_1, prob["sx_full"], w.D_compact, w.W,
            params, mode=mode, rng=np.random.default_rng(p2_seed),
        )
        m = _eval_demix_arm(res["cand_score"], res["Omega"], r_dec["x"], r_dec["Q"], prob, use_seed_beam_only=False)
        for k, v in m.items():
            row[f"{mode}_{k}"] = v
        if save_arr and mode in ("live_single", "discrete_pool", "frozen"):
            arrs[f"{gate_tag}_{mode}_Omega"] = res["Omega"]
            arrs[f"{gate_tag}_{mode}_K_wave"] = res["K_wave"]
            arrs[f"{gate_tag}_{mode}_cand_score"] = res["cand_score"]
    if save_arr:
        arrs[f"{gate_tag}_x_dec"] = r_dec["x"]
        arrs[f"{gate_tag}_Q_dec"] = r_dec["Q"]
        arrs[f"{gate_tag}_Omega_1"] = Omega_1
        arrs[f"{gate_tag}_is_p0"] = prob["is_p0"]
        arrs[f"{gate_tag}_is_new_cand"] = prob["is_new_cand"].astype(np.int64)
        arrs[f"{gate_tag}_seed_sites"] = prob["seed_sites"]
        arrs[f"{gate_tag}_held_sites"] = prob["held_sites"]
    return row, arrs


def _run_suite(mode: str, workers: int, params: ZeroClampBridgeParams) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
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
        g2_s = GATE2_Z30_NOCLAMP_35_SEEDS
        g3_s = GATE3_Z30_GALOIS11_DEMIX_SEEDS
        g4_s = GATE4_Z30_MIRROR_DEMIX_SEEDS

    frechet = {
        "D8": verify_frechet_gradients(D=8, W=10),
        "D12": verify_frechet_gradients(D=12, W=12),
    }
    rng0 = np.random.default_rng(77721)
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
    mirror_galois = verify_mirror_and_galois_laws()
    variational_env_grad = _measure_variational_env_grad()

    g1_z30_rows: List[Optional[Dict[str, Any]]] = [None] * len(g1_z30_s)
    g1_z42_rows: List[Optional[Dict[str, Any]]] = [None] * len(g1_z42_s)
    g1_dmx_rows: List[Optional[Dict[str, Any]]] = [None] * len(g1_z30_s)
    g2_res: List[Optional[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]] = [None] * len(g2_s)
    g3_res: List[Optional[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]] = [None] * len(g3_s)
    g4_res: List[Optional[Tuple[Dict[str, Any], Dict[str, np.ndarray]]]] = [None] * len(g4_s)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = []
        for idx, s in enumerate(g1_z42_s):
            futs.append(("g1_z42", idx, ex.submit(_worker_gate1_bridge, ("z42", s, params))))
        for idx, s in enumerate(g2_s):
            futs.append(("g2", idx, ex.submit(_worker_gate2, (s, params, idx == 0))))
        for idx, s in enumerate(g3_s):
            futs.append(("g3", idx, ex.submit(_worker_demix, ("g3", "galois11", s, params, idx == 0))))
        for idx, s in enumerate(g4_s):
            futs.append(("g4", idx, ex.submit(_worker_demix, ("g4", "mirror", s, params, idx == 0))))
        for idx, s in enumerate(g1_z30_s):
            futs.append(("g1_z30", idx, ex.submit(_worker_gate1_bridge, ("z30", s, params))))
            futs.append(("g1_dmx", idx, ex.submit(_worker_gate1_demix, (s, params))))

        for tag, idx, fut in futs:
            val = fut.result()
            if tag == "g1_z30":
                g1_z30_rows[idx] = val
            elif tag == "g1_z42":
                g1_z42_rows[idx] = val
            elif tag == "g1_dmx":
                g1_dmx_rows[idx] = val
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
        "experiment": "R-J1-Panel1",
        "mode": mode,
        "params_ref": {
            "R_batch": params.R_batch,
            "T_end": params.T_end,
            "T_cool": params.T_cool,
            "T_k_ar_start": params.T_k_ar_start,
            "T_k_ar_span": params.T_k_ar_span,
            "zero_clamp_verified": True,
            "T_wave_on": params.T_wave_on,
            "T_lock_end": params.T_lock_end,
            "T_win_open_end": params.T_win_open_end,
            "T_kw_start": params.T_kw_start,
            "T_kw_span": params.T_kw_span,
            "T_auto": params.t_auto(),
            "baseline_R_batch": params.baseline_R_batch,
            "S_seed": params.S_seed,
            "demix_R_batch": params.demix_R_batch,
            "demix_n_rounds": params.demix_n_rounds,
            "demix_eta_k_wave": params.demix_eta_k_wave,
            "demix_T_blend_end": params.demix_T_blend_end,
            "demix_T_end": params.demix_T_end,
            "dt_30": params.dt_for(30),
            "dt_42": params.dt_for(42),
        },
        "gate1": {
            "frechet": frechet,
            "gauge": gauge,
            "mirror_galois": mirror_galois,
            "variational_env_grad": variational_env_grad,
            "z30": g1_z30_rows,
            "z42": g1_z42_rows,
            "demix_z30": g1_dmx_rows,
        },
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
        "experiment": "R-J1-Panel1",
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
    ap = argparse.ArgumentParser(description="Experiment R-J1 Panel 1: Zero-Clamp Bridge & Blind Wave De-Mixing")
    ap.add_argument("--mode", choices=("dev", "production", "replay"), required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    params = ZeroClampBridgeParams()

    if args.mode == "dev":
        out_dir = args.out if args.out is not None else Path(tempfile.mkdtemp(prefix="rj1_dev_"))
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
        with tempfile.TemporaryDirectory(prefix="rj1_replay_") as tmp:
            tmp_dir = Path(tmp)
            rep_hashes = _write_artifacts(tmp_dir, raw, verdict, summary, arrays, pin_commit, per_file, b_sha)
            mismatches = []
            for fname in ("raw_results.json", "verdict.json", "summary.json", "raw_arrays.npz", "manifest.json", "receipts.sha256"):
                h_arch = _sha256_file(arch_dir / fname)
                h_rep = _sha256_file(tmp_dir / fname)
                if h_arch != h_rep:
                    mismatches.append((fname, h_arch, h_rep))
            if mismatches:
                raise RuntimeError(f"REPLAY MISMATCH: {mismatches}")
        wall = time.time() - t0
        print(f"REPLAY 100% BIT-EXACT in {wall:.1f}s | pin={pin_commit[:12]} | bundle={b_sha[:12]} | 6/6 artifacts verified")


if __name__ == "__main__":
    main()
