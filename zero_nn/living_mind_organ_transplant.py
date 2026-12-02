"""
`zero_nn.living_mind_organ_transplant` (v0.11.0) — Soft Coherence-Gated Cross-Company Pooling
& Pure-Physics `O(d) -> SO(D)` Living Mind Coupled-Oscillator Organ Docking Primitives.

Strict Zero-AI / Zero-NN / Pure Physics & Geometry:
  - ZERO PyTorch / MLX / JAX / Transformers / scikit-learn / backprop / SGD.
  - Strictly ZERO Python `argmax` / `argmin` / `sorted` inside `physical_c0_candidate_wta_decision`.
  - Preserves ALL 15 earlier `zero_nn` modules untouched.

Core Primitives:
  1. `harvest_soft_gated_multimodel_bundle`:
     Unifies the Phase Duality discovered in `EXP-NEXT-15` (`CONV-021`):
       - Applies a zero-label per-sector coherence gate
           w_{d,s} = COH_{d,s}^p  if COH_{d,s} >= max(abs_floor, rel_floor * max_{d'} COH_{d',s})
                   = 0            otherwise
         with canonical sub-linear exponent `p = 0.5` (`sqrt(COH)`), `abs_floor = 0.30`,
         `rel_floor = 0.45`.
       - Constructs each sector's shared Coherence Capital state fiber `Z_f` strictly from
         surviving gated-in donors (`w_{d,s} > 0`), preventing weak/corrupted/Byzantine donors
         from polluting either the static state manifold OR the Polar Procrustes gauge operators,
         while keeping competing competent donors in balanced constructive interference
         (Cross-Company Rival-Operator Cancellation).
  2. `embed_o_to_so_ambient` & `embed_vec_to_ambient_sphere`:
     Exact parity-padded isometric embedding `O(d) -> SO(D_amb)` (`d + 1 <= D_amb`):
       R_amb = block_diag(R, [[det(R)]], I_{D_amb - d - 1})
     Guarantees `||R_amb^T R_amb - I||_F < 1e-14`, `det(R_amb) == +1.0` (even for odd
     permutations / reflections), and exact `0.0` leakage outside coordinates `[0..d-1]`.
  3. `build_train_whitened_timecell_keys`:
     Strictly train-fitted symmetric Mahalanobis whitener `W = (G_train + eps I)^{-1/2}`
     on `Base` prompt embeddings (+) exact `SO(d_t)` cyclic time-cell rotor (`BellTransport`).
  4. `apply_angular_cue_noise`:
     Exact geodesic spherical rotation by exact `angle_deg` in an orthogonal tangent direction.
  5. `physical_c0_candidate_wta_decision`:
     Strictly ZERO-`argmax` continuous-time `C0` Stuart-Landau candidate winner-take-all ring
     using `LivingMindS2Body` directly. Fail-closed: if `n_lit != 1` or no port exceeds
     `win_thresh`, returns `chosen_idx = None` (physical abstention, never Python `argmax`!).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from .gauge_coherence_capital import _polar_orth_canonical
from .multimodel_geometric_harvesting import score_donor_sector_coherence
from .unsupervised_fiber_transfer import discover_unsupervised_transition_fiber


def _unit_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(arr))
    return arr / n if n > eps else np.zeros_like(arr)


def _row_l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        return _unit_vec(arr, eps=eps)
    n = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(n, eps)


def embed_o_to_so_ambient(R: np.ndarray, dim_target: int = 64) -> np.ndarray:
    """
    Exact parity-padded isometric embedding `O(d) -> SO(dim_target)` (`d + 1 <= dim_target`).
    Preserves exact orthogonality (`||R^T R - I||_F`) and guarantees `det(R_amb) = +1.0`
    while leaving coordinates `[0..d-1]` identical to `R` and `[d+1..dim_target-1]` at `I`.
    """
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.ndim != 2 or R_arr.shape[0] != R_arr.shape[1]:
        raise ValueError(f"Expected square matrix, got shape {R_arr.shape}")
    d = int(R_arr.shape[0])
    if d + 1 > int(dim_target):
        raise ValueError(f"dim_target={dim_target} must be >= d + 1 = {d + 1} for parity padding")
    R_amb = np.eye(int(dim_target), dtype=np.float64)
    R_amb[:d, :d] = R_arr
    det_r = float(np.linalg.det(R_arr))
    R_amb[d, d] = 1.0 if det_r >= 0.0 else -1.0
    return R_amb


def embed_vec_to_ambient_sphere(z: np.ndarray, dim_target: int = 64) -> np.ndarray:
    """Exact isometric zero-padded embedding `S^{d-1} -> S^{dim_target-1}`."""
    zv = _unit_vec(z)
    if len(zv) > int(dim_target):
        raise ValueError(f"Vector len {len(zv)} exceeds dim_target={dim_target}")
    out = np.zeros(int(dim_target), dtype=np.float64)
    out[: len(zv)] = zv
    return out


def apply_angular_cue_noise(
    v: np.ndarray,
    angle_deg: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Rotate unit vector `v in S^{D-1}` by exact geodesic angle `angle_deg` along a random
    unit tangent direction orthogonal to `v` (`<v, v_noisy> == cos(radians(angle_deg))`).
    """
    u = _unit_vec(v)
    if abs(float(angle_deg)) <= 1e-12:
        return u.copy()
    z = rng.standard_normal(len(u))
    z = z - float(np.dot(z, u)) * u
    z_norm = float(np.linalg.norm(z))
    if z_norm <= 1e-12:
        # Deterministic orthogonal fallback
        e = np.zeros_like(u)
        e[0 if abs(u[0]) < 0.9 else 1] = 1.0
        z = e - float(np.dot(e, u)) * u
        z_norm = float(np.linalg.norm(z))
    t_hat = z / z_norm
    rad = math.radians(float(angle_deg))
    return _unit_vec(math.cos(rad) * u + math.sin(rad) * t_hat)


def build_train_whitened_timecell_keys(
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    episode_slots_test: Sequence[int],
    *,
    sem_dim: int = 32,
    dim_out: int = 64,
    eps: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Construct `dim_out`-dimensional unit sensory-episode cues on `S^{dim_out-1}`:
      - `[0 : d_s]`: strictly train-fitted symmetric Mahalanobis whitener
        `W = (G_train + eps I)^{-1/2}` (ZERO test leakage: mean, subspace, and eigenvalues
        depend exclusively on `X_train_raw`).
      - `[d_s : dim_out]`: exact `SO(d_t)` orthogonal cyclic time-cell rotor (`R_time^slot u_0`),
        providing up to `d_t // 2` mutually orthogonal episode slots (`cos <= 0.50` even for
        identical-domain prompts).
    """
    X_tr = np.asarray(X_train_raw, dtype=np.float64)
    X_te = np.asarray(X_test_raw, dtype=np.float64)
    if len(episode_slots_test) != len(X_te):
        raise ValueError("episode_slots_test length must match X_test_raw rows")

    d_s = min(int(sem_dim), int(X_tr.shape[1]), int(dim_out) // 2)
    d_t = int(dim_out) - d_s
    n_slots = d_t // 2
    if n_slots < 1:
        raise ValueError(f"Need d_t >= 2 for time-cell rotor, got d_t={d_t}")

    mu = np.mean(X_tr, axis=0, keepdims=True)
    Xc_tr = X_tr - mu
    Xc_te = X_te - mu
    _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    Vs = Vt[:d_s].T
    Z_tr = Xc_tr @ Vs
    Z_te = Xc_te @ Vs
    cov = (Z_tr.T @ Z_tr) / float(max(1, len(Z_tr)))
    evals, evecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, 0.0) + float(eps))
    W = (evecs * inv_sqrt[None, :]) @ evecs.T
    S_tr = _row_l2_normalize(Z_tr @ W)
    S_te = _row_l2_normalize(Z_te @ W)

    # Exact orthogonal cyclic time-cell basis in R^{d_t}
    slot_vecs = np.zeros((n_slots, d_t), dtype=np.float64)
    for k in range(n_slots):
        slot_vecs[k, 2 * k] = 1.0

    K_te = np.zeros((len(S_te), int(dim_out)), dtype=np.float64)
    for i, sl in enumerate(episode_slots_test):
        K_te[i, :d_s] = S_te[i]
        K_te[i, d_s:] = slot_vecs[int(sl) % n_slots]
    K_te = _row_l2_normalize(K_te)

    K_tr = np.zeros((len(S_tr), int(dim_out)), dtype=np.float64)
    K_tr[:, :d_s] = S_tr
    K_tr[:, d_s] = 1.0
    K_tr = _row_l2_normalize(K_tr)

    diag: Dict[str, Any] = {
        "train_n": int(len(K_tr)),
        "test_n": int(len(K_te)),
        "sem_dim": int(d_s),
        "time_cell_dim": int(d_t),
        "n_orthogonal_slots": int(n_slots),
    }
    return K_tr, K_te, diag


def harvest_soft_gated_multimodel_bundle(
    donor_transitions: Dict[str, Sequence[Tuple[int, int, Hashable, Hashable]]],
    n_sectors: int,
    n_moves: int = 4,
    *,
    expected_steps_by_sector: Optional[Sequence[int]] = None,
    donor_paths_2step: Optional[Dict[str, Sequence[Tuple[int, int, int, Hashable, Hashable]]]] = None,
    donor_closed_loops: Optional[Dict[str, Sequence[Tuple[int, Sequence[int], Hashable]]]] = None,
    sector_init_symbols: Optional[Dict[int, Sequence[Hashable]]] = None,
    centroids: Optional[np.ndarray] = None,
    fiber_dim: int = 24,
    cc_steps: int = 80,
    shrink_lambda: float = 0.0,
    prior_strength: float = 2.0,
    power: float = 0.5,
    abs_coherence_floor: float = 0.30,
    rel_coherence_floor: float = 0.45,
    min_tau: float = 0.01,
    seed: int = 16001,
) -> Dict[str, Any]:
    """
    Zero-label Soft Coherence-Gated Multi-Model Geometric Harvesting.

    Unifies the `EXP-NEXT-15` Phase Duality:
      - Scores every `(donor, sector)` strictly via `score_donor_sector_coherence`
        (closed-loop holonomy + 2-step composition + Module 25 Active-Fiber Gauge PR).
      - Applies an explicit per-sector coherence gate:
          thresh_s = max(abs_coherence_floor, rel_coherence_floor * max_d COH_{d,s})
          w_{d,s}  = COH_{d,s}^power   if COH_{d,s} >= thresh_s
                   = 0.0               otherwise
        (If no donor clears `thresh_s`, safely falls back to the unique/top coherence donor.)
      - Builds each sector's shared Coherence Capital state fiber `Z_f` ONLY from transitions
        of gated-in donors (`w_{d,s} > 0`), preventing corrupted/weak/Byzantine donors from
        poisoning either the static state manifold OR the Polar Procrustes gauge operators.
      - Pools surviving donors softly (`power = 0.5` default), preserving Cross-Company
        Rival-Operator Cancellation while rejecting weak/poisoned donors (`w = 0`).
    """
    donors = list(donor_transitions.keys())
    if not donors:
        raise ValueError("donor_transitions must contain at least one donor")

    # 1. Zero-label tomography per donor x sector
    donor_scores: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for d_i, dn in enumerate(donors):
        sc = score_donor_sector_coherence(
            donor_transitions[dn],
            n_sectors=n_sectors,
            n_moves=n_moves,
            expected_steps_by_sector=expected_steps_by_sector,
            paths_2step=None if donor_paths_2step is None else donor_paths_2step.get(dn),
            closed_loops=None if donor_closed_loops is None else donor_closed_loops.get(dn),
            fiber_dim=fiber_dim,
            cc_steps=min(cc_steps, 60),
            prior_strength=prior_strength,
            power=power,
            min_tau=min_tau,
            seed=seed + 100 * d_i,
        )
        donor_scores[dn] = sc["sector_details"]

    # 2. Compute soft coherence-gated weights w_{d,s} per sector (strictly zero ground-truth labels!)
    weights_by_sector: Dict[int, Dict[str, float]] = {}
    gated_in_by_sector: Dict[int, List[str]] = {}
    gated_out_by_sector: Dict[int, List[str]] = {}
    thresholds_by_sector: Dict[int, float] = {}
    winner_per_sector: Dict[int, str] = {}

    for s in range(n_sectors):
        coh_map = {dn: float(donor_scores[dn][s]["coherence_score"]) for dn in donors}
        best_dn = max(donors, key=lambda dn: (coh_map[dn], float(donor_scores[dn][s]["n_transitions"])))
        best_coh = coh_map[best_dn]
        winner_per_sector[s] = best_dn
        thresh_s = max(float(abs_coherence_floor), float(rel_coherence_floor) * best_coh)
        thresholds_by_sector[s] = float(thresh_s)

        w_s: Dict[str, float] = {}
        in_s: List[str] = []
        out_s: List[str] = []
        for dn in donors:
            c_val = coh_map[dn]
            if c_val >= thresh_s and c_val > 0.0:
                w_s[dn] = float(c_val ** float(power)) if float(power) > 0.0 else 1.0
                in_s.append(dn)
            else:
                w_s[dn] = 0.0
                out_s.append(dn)

        # Fail-safe: if no donor cleared abs_coherence_floor, keep only best_dn
        if not in_s:
            w_s[best_dn] = max(float(min_tau), float(best_coh ** float(power)) if best_coh > 0.0 else 1.0)
            in_s = [best_dn]
            out_s = [dn for dn in donors if dn != best_dn]

        weights_by_sector[s] = w_s
        gated_in_by_sector[s] = in_s
        gated_out_by_sector[s] = out_s

    # 3. Build shared Coherence Capital state fiber strictly from gated-in donors' transitions!
    sector_fibers: Dict[int, Dict[str, Any]] = {}
    R_soft_gated = np.zeros((n_sectors, n_moves, fiber_dim, fiber_dim), dtype=np.float64)
    I_d = np.eye(fiber_dim, dtype=np.float64)
    max_orth_err = 0.0
    all_monotone_legal = True

    for s in range(n_sectors):
        gated_pairs: List[Tuple[Hashable, Hashable]] = []
        for dn in gated_in_by_sector[s]:
            for sec, _m, src, dst in donor_transitions[dn]:
                if int(sec) == s:
                    gated_pairs.append((src, dst))
        sym_set: set[Hashable] = set()
        for src, dst in gated_pairs:
            sym_set.add(src)
            sym_set.add(dst)
        if sector_init_symbols is not None and s in sector_init_symbols:
            for sym in sector_init_symbols[s]:
                sym_set.add(sym)
        state_vocab = sorted(sym_set, key=repr)
        if len(state_vocab) >= 2 and len(gated_pairs) > 0:
            fib = discover_unsupervised_transition_fiber(
                gated_pairs,
                state_vocab=state_vocab,
                dim=fiber_dim,
                p=1.0,
                n_steps=cc_steps,
                seed=seed + 3000 + s,
            )
        else:
            z_fallback = np.zeros((max(1, len(state_vocab)), fiber_dim), dtype=np.float64)
            z_fallback[:, 0] = 1.0
            fib = {
                "Z_fiber": z_fallback,
                "state_to_idx": {sym: i for i, sym in enumerate(state_vocab)},
                "idx_to_state": {i: sym for i, sym in enumerate(state_vocab)},
                "monotone_legal": True,
            }
        sector_fibers[s] = fib
        all_monotone_legal = all_monotone_legal and bool(fib["monotone_legal"])
        Z_f = fib["Z_fiber"]
        s2i = fib["state_to_idx"]

        for m in range(n_moves):
            M_acc = np.zeros((fiber_dim, fiber_dim), dtype=np.float64)
            w_tot = 0.0
            for dn in gated_in_by_sector[s]:
                wd = weights_by_sector[s][dn]
                if wd <= 0.0:
                    continue
                idx_p, idx_n = [], []
                for sec, mv, src, dst in donor_transitions[dn]:
                    if int(sec) == s and int(mv) == m and src in s2i and dst in s2i:
                        idx_p.append(s2i[src])
                        idx_n.append(s2i[dst])
                if idx_p:
                    Zp = Z_f[np.asarray(idx_p, dtype=np.int64)]
                    Zn = Z_f[np.asarray(idx_n, dtype=np.int64)]
                    # Row-vector moment Zp^T Zn matches rollout_associative_step_chain z_n = z_p @ R
                    M_acc += wd * (Zp.T @ Zn)
                    w_tot += wd * float(len(idx_p))

            if w_tot > 0.0 and float(np.linalg.norm(M_acc, ord="fro")) > 1e-12:
                if float(shrink_lambda) > 0.0:
                    M_eff = M_acc + float(shrink_lambda) * I_d
                else:
                    M_eff = M_acc
                R_op = _polar_orth_canonical(M_eff)
            else:
                R_op = I_d.copy()
            R_soft_gated[s, m] = R_op
            orth_e = float(np.linalg.norm(R_op.T @ R_op - I_d, ord="fro"))
            if orth_e > max_orth_err:
                max_orth_err = orth_e

    cents = (
        np.asarray(centroids, dtype=np.float64)
        if centroids is not None
        else np.eye(n_sectors, dtype=np.float64)
    )
    bundle = {
        "sector_fibers": sector_fibers,
        "bank": {
            "centroids": cents,
            "R_sectors": R_soft_gated,
            "n_sectors": int(n_sectors),
            "n_moves": int(n_moves),
            "dim": int(fiber_dim),
        },
    }
    return {
        "bundle": bundle,
        "donor_scores": donor_scores,
        "weights_by_sector": weights_by_sector,
        "gated_in_by_sector": gated_in_by_sector,
        "gated_out_by_sector": gated_out_by_sector,
        "thresholds_by_sector": thresholds_by_sector,
        "winner_per_sector": winner_per_sector,
        "max_orth_err": float(max_orth_err),
        "all_monotone_legal": bool(all_monotone_legal),
    }


def physical_c0_candidate_wta_decision(
    y_recalled_amb: np.ndarray,
    cand_vecs_amb: Sequence[np.ndarray],
    body_cls: Any,
    cfg_cls: Any,
    seed: int,
    *,
    win_thresh: float = 0.80,
    n_steps: int = 160,
    g_recall: float = 20.0,
    mu_recall: float = 0.60,
    recall_drive_power: float = 4.0,
) -> Dict[str, Any]:
    """
    Strictly ZERO-`argmax` physical candidate decision ring powered by `LivingMindS2Body`'s
    continuous-time Stuart-Landau `C0` lateral-inhibition ODE.

    Stores the `n_c` candidate state prototypes mapped to orthonormal physical output ports
    `e_0 .. e_{n_c - 1}` inside a dedicated `(n_c + 4)`-register `LivingMindS2Body` decision ring,
    presents `y_recalled_amb`, and reads the physical mouth superposition `ports = y_out[:n_c]`.
    Strictly fail-closed:
      - If `n_lit == 1` and a unique port exceeds `win_thresh`, returns that port index.
      - Otherwise returns `chosen_idx = None` (physical abstention; ZERO `argmax` fallback!).
    """
    n_c = len(cand_vecs_amb)
    dim = len(y_recalled_amb)
    if n_c < 2:
        raise ValueError(f"Need at least 2 candidates, got {n_c}")
    if n_c > dim:
        raise ValueError(f"n_c={n_c} exceeds ambient dim={dim}")

    cfg_dec = cfg_cls(
        dim=dim,
        n_fast_registers=n_c + 4,
        n_outer_registers=0,
        n_steps=int(n_steps),
        gap_steps=12,
        g_recall=float(g_recall),
        mu_recall=float(mu_recall),
        recall_drive_power=float(recall_drive_power),
    )
    dec = body_cls(cfg_dec, seed=int(seed))
    for c_i in range(n_c):
        e_i = np.zeros(dim, dtype=np.float64)
        e_i[c_i] = 1.0
        dec.present_and_learn(cand_vecs_amb[c_i], e_i, commit_broadcast=0.0)

    rec = dec.query_recall(y_recalled_amb)
    ports = np.asarray(rec["y_out"][:n_c], dtype=np.float64)
    n_lit = int(rec["n_lit"])

    # Strictly threshold-based port detection (ZERO argmax / argmin / sorted!)
    chosen_idx: Optional[int] = None
    if n_lit == 1:
        active_ports = [i for i in range(n_c) if float(ports[i]) > float(win_thresh)]
        if len(active_ports) == 1:
            chosen_idx = int(active_ports[0])

    return {
        "chosen_idx": chosen_idx,
        "n_lit": n_lit,
        "ports": ports,
        "abstained": bool(chosen_idx is None),
        "t_stop": int(rec.get("t_stop", int(n_steps))),
    }
