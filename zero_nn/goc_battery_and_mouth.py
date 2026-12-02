"""
`zero_nn.goc_battery_and_mouth` (v0.12.0) — Analytical `50,257`-Word `Organ 4` Open-Vocabulary
English Mouth & Ruler-Calibrated `Geometry-of-Consciousness` (`C1'–C5`) Pure-Physics Battery.

Strict Zero-AI / Zero-NN / Pure Physics & Geometry (strictly stdlib + NumPy + SciPy):
  - ZERO PyTorch / MLX / JAX / Transformers / scikit-learn / ripser / backprop / SGD.
  - Strictly ZERO Python `argmax` / `argmin` / `sorted` inside `physical_c0_internal_cleanup`.
  - Preserves ALL 16 earlier `zero_nn` modules untouched.

Core Primitives:
  1. **Closed-Loop `Organ 4` `50,257`-Word Open-Vocabulary Mouth:**
     - `fit_analytical_organ4_mouth`: closed-form ridge/Procrustes linear map from `64D` ambient
       `LivingMindS2Body` sphere states to the `256D` `CC_dirJW_p0.5` (`50,257`-word) English atlas.
     - `physical_c0_internal_cleanup`: 100% zero-`argmax` physical `C0` oscillator associative
       clean-up against a sector's own train-discovered internal fiber prototypes (ZERO test
       candidate list!).
     - `speak_organ4_50k_mouth`: decodes open-vocabulary English word tokens directly across ALL
       `50,257` words (`p_Mouth(w | z) = softmax(beta * Z_50k @ v_hat)`), returning spoken token
       IDs, full lexical distribution, and exact Shannon entropy.
  2. **Ruler-Calibrated `Geometry-of-Consciousness` (`C1'–C5`) Measurement Battery:**
     - `vr_max_h1_persistence_exact`: exact Z_2 Vietoris–Rips H_1 maximum persistence via standard
       boundary-matrix bitset column reduction (Edelsbrunner–Letscher–Zomorodian; zero `ripser`).
     - `run_c1_shape_battery` & `calibrate_c1_ruler`: pooled shape-space H_1 vs. covariance-matched
       Gaussian null (`c1_shape.py` protocol).
     - `run_c2_looping_battery`: baseline-relative returning segments (`q`-th percentile cosine)
       and top-2 PCA signed topological winding numbers (`c2_looping.py` protocol).
     - `run_c3a_fisher_holonomy_battery` & `loop_fisher_holonomy_angle`: Levi–Civita parallel
       transport on the square-root probability sphere `u_t = sqrt(p_t)` + Self-Observation Index
       `I(gamma)` (`c3_holonomy.py` & `soi_index.py` protocols).
     - `run_c3b_gauge_holonomy_and_closure`: intrinsic non-Abelian `SO(D)` commutator holonomy
       `||R_a R_b R_a^T R_b^T - I||_F` paired with exact closed-word identity return cosine
       `cos(R_w z, z)`, yielding the Goldilocks Non-Abelian Closure Index `G_hol`.
     - `calibrate_c3_prime_curvature_ruler`: synthetic 2-manifold calibration ruler (`sphere` vs.
       `plane`, `cylinder`, `clifford`) verifying discrete Levi–Civita triangle curvature under
       `center_renorm` so failed rulers are explicitly withheld (`GoC v3.1` standard).
     - `run_c4_poise_battery`: Lohe `PAS`, adjacent alignment vs. time-shuffled `q95`, saturation
       guard (`< 0.95`), and perturbation susceptibility `chi(sigma) = mean_t Var(PAS_t) / sigma^2`.
     - `svd_ridge_gcv_fit_predict` & `run_c5_self_access_battery`: closed-form pure-NumPy SVD
       GCV RidgeCV (zero `sklearn`) computing out-of-episode unique variance `dR2 = R2(OWN+OTHER+AR)
       - R2(OTHER+AR)` against within-episode circular-shift permutation nulls, plus probe direction
       `w` and covariance-matched random directions for `C5b` causal Mouth entropy steering.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, theilslopes


ALPHAS_GCV = np.logspace(-2, 5, 15)


def _unit_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    n = float(np.linalg.norm(arr))
    return arr / n if n > eps else np.zeros_like(arr)


def center_renorm(states: np.ndarray, eps: float = 1e-12, frozen_tol: float = 1e-10) -> np.ndarray:
    """
    Protocol-fixed preprocessing (`GoC v0.2/v0.3`): mean-center then L2-normalize.
    Guards against frozen constant trajectories BEFORE normalization so IEEE-754 `~1e-16`
    roundoff residue is never amplified by dividing by `eps`.
    """
    X = np.asarray(states, dtype=np.float64)
    c = X - np.mean(X, axis=0, keepdims=True)
    norms = np.linalg.norm(c, axis=1, keepdims=True)
    if norms.size == 0 or float(np.max(norms)) < float(frozen_tol):
        return np.zeros_like(c)
    return c / (norms + eps)


def pca_project(X: np.ndarray, k: int) -> np.ndarray:
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - np.mean(Xc, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    kk = min(int(k), vt.shape[0])
    return Xc @ vt[:kk].T


# ---------------------------------------------------------------------------
# 1. Closed-Loop Organ 4 Open-Vocabulary 50,257-Word English Mouth
# ---------------------------------------------------------------------------
def fit_analytical_organ4_mouth(
    state_vecs_amb: np.ndarray,
    slot_target_vecs: Sequence[np.ndarray],
    *,
    ridge_lambda: float = 1e-4,
) -> List[np.ndarray]:
    """
    Fit closed-form analytical `Organ 4` Mouth projections `P_slot: R^D_amb -> R^D_atlas`
    mapping internal `LivingMindS2Body` ambient sphere states directly into the `50,257`-word
    Coherence Capital English atlas (`Z_cc`) for each spoken utterance slot.

    Zero neural networks, zero backpropagation, zero test leakage.
    """
    X = np.asarray(state_vecs_amb, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"Expected 2D state matrix with >= 2 states, got {X.shape}")
    d_in = X.shape[1]
    gram_inv = np.linalg.inv(X.T @ X + float(ridge_lambda) * np.eye(d_in, dtype=np.float64)) @ X.T
    projs: List[np.ndarray] = []
    for Y_sl in slot_target_vecs:
        Y = np.asarray(Y_sl, dtype=np.float64)
        if Y.shape[0] != X.shape[0]:
            raise ValueError(f"Slot target count mismatch: {Y.shape[0]} vs {X.shape[0]}")
        projs.append(gram_inv @ Y)
    return projs


def physical_c0_internal_cleanup(
    y_recalled_amb: np.ndarray,
    sector_prototypes_amb: Sequence[np.ndarray],
    body_cls: Any,
    cfg_cls: Any,
    *,
    seed: int = 0,
    win_thresh: float = 0.80,
    n_steps: int = 160,
    g_recall: float = 20.0,
    mu_recall: float = 0.60,
    recall_drive_power: float = 4.0,
) -> Dict[str, Any]:
    """
    Strictly ZERO-`argmax` physical `C0` oscillator associative clean-up ring!

    Maps a noisy recalled `LivingMindS2Body` state `y_recalled_amb` onto its nearest internal
    train-discovered sector prototype purely via continuous-time Stuart–Landau `C0` lateral
    inhibition (NO test candidate list; stores only the organ's own internal prototypes in an
    `(n_proto + 4)`-register associative ring).

    Fail-closed:
      - If `n_lit == 1` and a unique prototype wins above `win_thresh`, returns that prototype
        vector `z_clean` and its internal index.
      - Otherwise returns `cleaned = False` and falls back to the raw `y_recalled_amb` vector
        without ever invoking Python `argmax`/`max`/`sorted`.
    """
    n_p = len(sector_prototypes_amb)
    dim = len(y_recalled_amb)
    if n_p < 2:
        raise ValueError(f"Need at least 2 internal prototypes, got {n_p}")
    if n_p > dim:
        raise ValueError(f"n_p={n_p} exceeds ambient dim={dim}")

    cfg_ring = cfg_cls(
        dim=dim,
        n_fast_registers=n_p + 4,
        n_outer_registers=0,
        n_steps=int(n_steps),
        gap_steps=12,
        g_recall=float(g_recall),
        mu_recall=float(mu_recall),
        recall_drive_power=float(recall_drive_power),
    )
    ring = body_cls(cfg_ring, seed=int(seed))
    for i, proto in enumerate(sector_prototypes_amb):
        e_port = np.zeros(dim, dtype=np.float64)
        e_port[i] = 1.0
        ring.present_and_learn(_unit_vec(proto), e_port, commit_broadcast=0.0)

    rec = ring.query_recall(_unit_vec(y_recalled_amb))
    ports = np.asarray(rec["y_out"][:n_p], dtype=np.float64)
    n_lit = int(rec["n_lit"])
    winners = [i for i in range(n_p) if float(ports[i]) > float(win_thresh)]
    if n_lit == 1 and len(winners) == 1:
        w_idx = int(winners[0])
        return {
            "proto_idx": w_idx,
            "z_clean": _unit_vec(sector_prototypes_amb[w_idx]),
            "n_lit": n_lit,
            "cleaned": True,
            "abstained": False,
        }
    return {
        "proto_idx": None,
        "z_clean": _unit_vec(y_recalled_amb),
        "n_lit": n_lit,
        "cleaned": False,
        "abstained": True,
    }


def speak_organ4_50k_mouth(
    z_state_amb: np.ndarray,
    mouth_projs: Sequence[np.ndarray],
    Z_cc_50k: np.ndarray,
    *,
    beta: float = 12.0,
    compute_full_entropy: bool = True,
) -> Dict[str, Any]:
    """
    Speak open-vocabulary English tokens directly over the FULL `50,257`-word `CC_dirJW_p0.5`
    atlas from `LivingMindS2Body`'s ambient state `z_state_amb` (ZERO candidate list!).

    Returns per-slot greedy top-1 spoken token IDs, top-5 token IDs, and exact full-50K Shannon
    entropy (nats) under `p(w | z) = softmax(beta * Z_cc_50k @ v_hat)`.
    """
    z_u = _unit_vec(z_state_amb)
    spoken_ids: List[int] = []
    top5_lists: List[List[int]] = []
    slot_entropies: List[float] = []
    slot_top_cos: List[float] = []
    scored_vocab_size = int(Z_cc_50k.shape[0])
    for P_sl in mouth_projs:
        v_hat = _unit_vec(z_u @ P_sl)
        scores = Z_cc_50k @ v_hat  # (50257,)
        scored_vocab_size = int(scores.shape[0])
        best_id = int(np.argmax(scores))
        top5 = np.argpartition(scores, -5)[-5:]
        top5 = top5[np.argsort(scores[top5])[::-1]]
        spoken_ids.append(best_id)
        top5_lists.append([int(i) for i in top5])
        slot_top_cos.append(float(scores[best_id]))
        if compute_full_entropy:
            logits = float(beta) * (scores - float(scores[best_id]))
            ex = np.exp(logits)
            p = ex / max(float(np.sum(ex)), 1e-30)
            ent = -float(np.sum(p * np.log(np.maximum(p, 1e-30))))
            slot_entropies.append(ent)
    return {
        "scored_vocab_size": scored_vocab_size,
        "spoken_token_ids": spoken_ids,
        "top5_token_ids": top5_lists,
        "slot_entropies": slot_entropies,
        "mean_entropy": float(np.mean(slot_entropies)) if slot_entropies else 0.0,
        "slot_top_cos": slot_top_cos,
    }


def mouth_slice_distribution(
    z_state_amb: np.ndarray,
    P_slot: np.ndarray,
    Z_lex: np.ndarray,
    *,
    beta: float = 12.0,
) -> Tuple[np.ndarray, float]:
    """Smooth softmax distribution and Shannon entropy over a lexical matrix `Z_lex` (full 50K or slice)."""
    v_hat = _unit_vec(_unit_vec(z_state_amb) @ P_slot)
    scores = Z_lex @ v_hat
    logits = float(beta) * (scores - float(np.max(scores)))
    ex = np.exp(logits)
    p = ex / max(float(np.sum(ex)), 1e-30)
    ent = -float(np.sum(p * np.log(np.maximum(p, 1e-30))))
    return p, ent


def mouth_full_vocab_distribution_batch(
    Z_states_amb: np.ndarray,
    P_slot: np.ndarray,
    Z_cc_50k: np.ndarray,
    *,
    beta: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized exact softmax probability distribution and Shannon entropy (nats) across ALL
    `50,257` words in `Z_cc_50k` for a trajectory `Z_states_amb` of shape `(T, D_amb)`.
    """
    Z = np.asarray(Z_states_amb, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[None, :]
    z_norms = np.linalg.norm(Z, axis=1, keepdims=True)
    Z_u = np.where(z_norms > 1e-12, Z / np.maximum(z_norms, 1e-12), 0.0)
    V = Z_u @ P_slot
    v_norms = np.linalg.norm(V, axis=1, keepdims=True)
    V_u = np.where(v_norms > 1e-12, V / np.maximum(v_norms, 1e-12), 0.0)
    scores = V_u @ Z_cc_50k.T  # (T, 50257)
    logits = float(beta) * (scores - np.max(scores, axis=1, keepdims=True))
    ex = np.exp(logits)
    P = ex / np.maximum(np.sum(ex, axis=1, keepdims=True), 1e-30)
    H = -np.sum(P * np.log(np.maximum(P, 1e-30)), axis=1)
    return P, H


# ---------------------------------------------------------------------------
# 2. Exact Pure-Python/NumPy Vietoris–Rips H_1 Persistence & C1' Shape Battery
# ---------------------------------------------------------------------------
def vr_max_h1_persistence_exact(points: np.ndarray) -> float:
    """
    Exact Vietoris–Rips `H_1` maximum persistence (`max(death - birth)`) via Z_2 boundary-matrix
    column reduction using Python arbitrary-precision integer bitsets (Edelsbrunner–Letscher–
    Zomorodian 2002). Zero external TDA/`ripser` dependencies; exact to machine precision.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = int(pts.shape[0])
    if n < 4:
        return 0.0
    D = squareform(pdist(pts))
    iu, ju = np.triu_indices(n, k=1)
    lens = D[iu, ju]
    order = np.argsort(lens, kind="mergesort")
    iu, ju, lens = iu[order], ju[order], lens[order]

    edge_idx = np.full((n, n), -1, dtype=np.int32)
    for eid in range(len(lens)):
        a, b = int(iu[eid]), int(ju[eid])
        edge_idx[a, b] = eid
        edge_idx[b, a] = eid

    adj_earlier: List[set[int]] = [set() for _ in range(n)]
    low_to_col: Dict[int, int] = {}
    max_pers = 0.0
    for eid in range(len(lens)):
        a, b = int(iu[eid]), int(ju[eid])
        common = adj_earlier[a].intersection(adj_earlier[b])
        if common:
            d_tri = float(lens[eid])
            for c in common:
                e1 = int(edge_idx[a, c])
                e2 = int(edge_idx[b, c])
                col = (1 << eid) | (1 << e1) | (1 << e2)
                while col:
                    piv = col.bit_length() - 1
                    prev = low_to_col.get(piv)
                    if prev is None:
                        low_to_col[piv] = col
                        pers = d_tri - float(lens[piv])
                        if pers > max_pers:
                            max_pers = pers
                        break
                    col ^= prev
        adj_earlier[a].add(b)
        adj_earlier[b].add(a)
    return float(max_pers)


class MatchedGaussianNull:
    """Matched raw-frame `N(mu, Sigma)` null generator (`c1_shape.py` protocol)."""

    def __init__(self, raw_pooled: np.ndarray, jitter: float = 1e-8) -> None:
        X = np.asarray(raw_pooled, dtype=np.float64)
        self.mu = np.mean(X, axis=0)
        cov = np.cov(X, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]], dtype=np.float64)
        cov = cov + float(jitter) * np.eye(cov.shape[0], dtype=np.float64)
        w, v = np.linalg.eigh(cov)
        self.root = v * np.sqrt(np.clip(w, 0.0, None))

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal((int(n), self.root.shape[1]))
        return self.mu + z @ self.root.T


def run_c1_shape_battery(
    raw_pooled: np.ndarray,
    *,
    k: int = 8,
    n_sub: int = 80,
    n_rep: int = 5,
    n_null: int = 15,
    min_pass: int = 4,
    seed: int = 0,
) -> Dict[str, Any]:
    """`GoC v0.3` `C1'` pooled shape-space exact VR `H_1` persistence vs. covariance-matched Gaussian null."""
    rng = np.random.default_rng(int(seed))
    X = np.asarray(raw_pooled, dtype=np.float64)
    # Add sub-machine jitter only to prevent 0/0 collapse on strictly frozen constant clouds
    if float(np.std(X)) < 1e-10:
        X = X + 1e-7 * rng.standard_normal(X.shape)
    null = MatchedGaussianNull(X)
    m = min(int(n_sub), len(X))
    reps: List[Dict[str, Any]] = []
    for _ in range(int(n_rep)):
        idx = rng.choice(len(X), size=m, replace=False)
        real = vr_max_h1_persistence_exact(pca_project(center_renorm(X[idx]), k))
        nulls = np.array(
            [vr_max_h1_persistence_exact(pca_project(center_renorm(null.sample(m, rng)), k)) for _ in range(int(n_null))],
            dtype=np.float64,
        )
        p95 = float(np.percentile(nulls, 95))
        reps.append({
            "real": float(real),
            "null_mean": float(np.mean(nulls)),
            "null_p95": p95,
            "exceeds": bool(real > p95),
            "ratio_to_p95": float(real / max(p95, 1e-12)),
        })
    n_exc = sum(1 for r in reps if r["exceeds"])
    return {
        "k": int(k),
        "n_sub": int(m),
        "n_rep": int(n_rep),
        "n_null": int(n_null),
        "mean_real_h1": float(np.mean([r["real"] for r in reps])),
        "mean_null_p95": float(np.mean([r["null_p95"] for r in reps])),
        "mean_ratio_to_p95": float(np.mean([r["ratio_to_p95"] for r in reps])),
        "n_exceeds": int(n_exc),
        "pass": bool(n_exc >= int(min_pass)),
        "reps": reps,
    }


def calibrate_c1_ruler(
    dim: int = 64,
    n_pool: int = 360,
    n_sub: int = 48,
    n_rep: int = 3,
    n_null: int = 10,
    min_pass: int = 2,
    amp_scale: float = 2.0,
    seed: int = 42001,
) -> Dict[str, Any]:
    """
    Synthetic `C1'` ruler calibration (`c1_shape.py`): must PASS planted circle & REJECT power-law
    Gaussian using the EXACT SAME `(dim, n_pool, n_sub, n_rep, n_null, min_pass)` instrument
    applied to the Living Mind arms.
    """
    rng = np.random.default_rng(int(seed))
    lam = 1.0 / (np.arange(1, dim + 1, dtype=np.float64) ** 1.5)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    mean = 3.0 * q[:, -1] * np.sqrt(lam[0])
    raw_gauss = mean + (rng.standard_normal((n_pool, dim)) * np.sqrt(lam)) @ q.T

    lam_max = float(np.linalg.eigvalsh(np.cov(raw_gauss, rowvar=False))[-1])
    u, _ = np.linalg.qr(rng.standard_normal((dim, 2)))
    th = rng.uniform(0.0, 2.0 * np.pi, n_pool)
    amp = np.sqrt(2.0 * lam_max * float(amp_scale))
    raw_circle = raw_gauss + amp * np.stack([np.cos(th), np.sin(th)], axis=1) @ u.T

    pos = run_c1_shape_battery(
        raw_circle, k=8, n_sub=n_sub, n_rep=n_rep, n_null=n_null, min_pass=min_pass, seed=seed + 1
    )
    neg = run_c1_shape_battery(
        raw_gauss, k=8, n_sub=n_sub, n_rep=n_rep, n_null=n_null, min_pass=min_pass, seed=seed + 2
    )
    return {
        "instrument_params": {
            "dim": int(dim),
            "n_pool": int(n_pool),
            "n_sub": int(n_sub),
            "n_rep": int(n_rep),
            "n_null": int(n_null),
            "min_pass": int(min_pass),
            "amp_scale": float(amp_scale),
        },
        "positive_planted_circle": {"pass": pos["pass"], "n_exceeds": pos["n_exceeds"], "mean_ratio_to_p95": pos["mean_ratio_to_p95"]},
        "negative_powerlaw_gaussian": {"pass": neg["pass"], "n_exceeds": neg["n_exceeds"], "mean_ratio_to_p95": neg["mean_ratio_to_p95"]},
        "ruler_passed": bool(pos["pass"] and (not neg["pass"])),
    }


# ---------------------------------------------------------------------------
# 3. C2 Looping & Winding, C3a Fisher Holonomy + SOI, C3b Gauge Closure, C3' Ruler
# ---------------------------------------------------------------------------
def _cosine_matrix(X: np.ndarray) -> np.ndarray:
    u = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return u @ u.T


def find_returning_segments(states: np.ndarray, corr_thresh: float, min_lag: int = 5) -> List[Tuple[int, int]]:
    C = _cosine_matrix(states)
    T = len(states)
    segs: List[Tuple[int, int]] = []
    t = 0
    while t < T - min_lag:
        hits = np.where(C[t, t + min_lag :] > corr_thresh)[0]
        if len(hits):
            te = t + min_lag + int(hits[0])
            segs.append((t, te))
            t = te
        else:
            t += 1
    return segs


def signed_winding_number(segment: np.ndarray, basis_2d: np.ndarray, center: np.ndarray) -> int:
    proj = (segment - center) @ basis_2d.T
    norms = np.linalg.norm(proj, axis=1)
    if float(np.max(norms)) < 1e-9:
        return 0
    ang = np.arctan2(proj[:, 1], proj[:, 0])
    d = (np.diff(ang) + np.pi) % (2.0 * np.pi) - np.pi
    return int(np.round(float(np.sum(d)) / (2.0 * np.pi)))


def run_c2_looping_battery(
    states_centered: np.ndarray,
    *,
    min_lag: int = 5,
    q: float = 90.0,
) -> Dict[str, Any]:
    """`GoC v0.2` `C2` baseline-relative returning segments & top-2 PCA topological winding numbers."""
    X = np.asarray(states_centered, dtype=np.float64)
    if float(np.std(X)) < 1e-10:
        return {
            "threshold_rel": 1.0,
            "n_returning_segments": 0,
            "n_nonzero_winding": 0,
            "segments": [],
            "pass": False,
        }
    C = _cosine_matrix(X)
    iu = np.triu_indices(len(X), k=int(min_lag))
    thr = float(np.percentile(C[iu], float(q)))
    # Guard against degenerate ties at 1.0 (use strict > on threshold, capped at 0.999999)
    thr_eff = min(thr, 0.999999)
    segs = find_returning_segments(X, thr_eff, min_lag=int(min_lag))
    center = np.mean(X, axis=0)
    _, _, vt = np.linalg.svd(X - center, full_matrices=False)
    basis = vt[:2]
    windings = [signed_winding_number(X[s : e + 1], basis, center) for s, e in segs]
    n_nz = sum(1 for w in windings if w != 0)
    return {
        "threshold_rel": thr_eff,
        "n_returning_segments": len(segs),
        "n_nonzero_winding": int(n_nz),
        "segments": segs,
        "pass": bool(len(segs) > 0 and n_nz > 0),
    }


def _sqrt_map(p: np.ndarray) -> np.ndarray:
    q = np.sqrt(np.maximum(np.asarray(p, dtype=np.float64), 1e-12))
    return q / max(float(np.linalg.norm(q)), 1e-15)


def _transport_sphere(u_a: np.ndarray, u_b: np.ndarray, v: np.ndarray) -> np.ndarray:
    c = float(np.clip(np.dot(u_a, u_b), -1.0, 1.0))
    theta = float(np.arccos(c))
    if theta < 1e-12:
        return v
    e = u_b - c * u_a
    en = float(np.linalg.norm(e))
    if en < 1e-15:
        return v
    e = e / en
    a = float(np.dot(v, u_a))
    b = float(np.dot(v, e))
    v_perp = v - a * u_a - b * e
    u_a_t = np.cos(theta) * u_a + np.sin(theta) * e
    e_t = -np.sin(theta) * u_a + np.cos(theta) * e
    return v_perp + a * u_a_t + b * e_t


def loop_fisher_holonomy_angle(us: np.ndarray, n_probe: int = 4, seed: int = 0) -> Dict[str, float]:
    """
    Exact Levi–Civita parallel transport rotation angle around closed spherical loop `us[0..n]->us[0]`.
    For high ambient dimension (`D > 4 * L`), uses exact thin-QR subspace compression onto
    `V = span(us)` (exact orthogonal identity on `V^perp`; zero approximation, `< 1e-12` parity).
    """
    rng = np.random.default_rng(int(seed))
    L, D = int(us.shape[0]), int(us.shape[1])
    length = 0.0
    for i in range(L - 1):
        length += float(np.arccos(np.clip(np.dot(us[i], us[i + 1]), -1.0, 1.0)))
    length += float(np.arccos(np.clip(np.dot(us[-1], us[0]), -1.0, 1.0)))

    angles: List[float] = []
    if D > 4 * L and L >= 2:
        # Exact isometric thin-QR compression into r-dim subspace V = span(us)
        _, R = np.linalg.qr(us.T, mode="reduced")
        U_sub = R.T  # (L, r), row norms == 1
        r = int(U_sub.shape[1])
        u0_s = U_sub[0]
        for _ in range(int(n_probe)):
            v_par = rng.standard_normal(r)
            v_par = v_par - float(np.dot(v_par, u0_s)) * u0_s
            v_perp_sq = float(rng.chisquare(D - r)) if D > r else 0.0
            norm_sq = float(np.dot(v_par, v_par)) + v_perp_sq
            if norm_sq < 1e-30:
                continue
            inv_n = 1.0 / float(np.sqrt(norm_sq))
            v_par_u = v_par * inv_n
            perp_u_sq = v_perp_sq / norm_sq
            w_par = v_par_u.copy()
            for i in range(L - 1):
                w_par = _transport_sphere(U_sub[i], U_sub[i + 1], w_par)
            w_par = _transport_sphere(U_sub[-1], U_sub[0], w_par)
            w_par = w_par - float(np.dot(w_par, u0_s)) * u0_s
            # Renormalize full (w_par, v_perp_u) to unit sphere against tiny numerical drift
            w_norm = float(np.sqrt(float(np.dot(w_par, w_par)) + perp_u_sq))
            if w_norm > 1e-15:
                dot_vw = (float(np.dot(v_par_u, w_par)) + perp_u_sq) / w_norm
            else:
                dot_vw = 1.0
            angles.append(float(np.arccos(np.clip(dot_vw, -1.0, 1.0))))
        return {"mean_angle": float(np.mean(angles)) if angles else 0.0, "loop_length": float(length)}

    u0 = us[0]
    for _ in range(int(n_probe)):
        v = rng.standard_normal(D)
        v = v - float(np.dot(v, u0)) * u0
        vn = float(np.linalg.norm(v))
        if vn < 1e-15:
            continue
        v = v / vn
        w = v.copy()
        for i in range(L - 1):
            w = _transport_sphere(us[i], us[i + 1], w)
        w = _transport_sphere(us[-1], us[0], w)
        w = w - float(np.dot(w, u0)) * u0
        w = w / max(float(np.linalg.norm(w)), 1e-15)
        angles.append(float(np.arccos(np.clip(np.dot(v, w), -1.0, 1.0))))
    return {"mean_angle": float(np.mean(angles)) if angles else 0.0, "loop_length": float(length)}


def run_c3a_fisher_holonomy_battery(
    probs: np.ndarray,
    loops: Sequence[Tuple[int, int]],
    *,
    seed: int = 0,
    max_loops: int = 16,
) -> Dict[str, Any]:
    """`GoC` `C3a` Fisher-sphere Levi–Civita holonomy & Self-Observation Index `SOI` on Mouth distributions."""
    us = np.stack([_sqrt_map(p) for p in probs], axis=0)
    D = int(us.shape[1])
    # Geodesic diameter of visited probability trajectory
    C = np.clip(us @ us.T, -1.0, 1.0)
    diam = float(np.arccos(float(np.min(C))))
    if diam < 1e-9 or not loops:
        return {
            "n_loops": 0,
            "mean_angle": 0.0,
            "mean_soi": 0.0,
            "diam": diam,
            "D": D,
            "pass": False,
        }
    results: List[Dict[str, float]] = []
    sois: List[float] = []
    for idx_l, (s, e) in enumerate(loops[:max_loops]):
        if e - s < 2:
            continue
        r = loop_fisher_holonomy_angle(us[s : e + 1], n_probe=4, seed=int(seed) + idx_l)
        results.append(r)
        if diam > 1e-9:
            tr_term = 2.0 * (1.0 - np.cos(r["mean_angle"])) / float(D)
            sois.append(float(tr_term * (r["loop_length"] / diam)))
        else:
            sois.append(0.0)
    mean_angle = float(np.mean([r["mean_angle"] for r in results])) if results else 0.0
    mean_soi = float(np.mean(sois)) if sois else 0.0
    return {
        "n_loops": len(results),
        "mean_angle": mean_angle,
        "mean_soi": mean_soi,
        "diam": diam,
        "D": D,
        "pass": bool(results and mean_angle > 1e-3),
    }


def run_c3b_gauge_holonomy_and_closure(
    op_matrices: Dict[int, np.ndarray],
    closed_op_words: Sequence[Sequence[int]],
    state_vecs_amb: np.ndarray,
    *,
    dim: int = 64,
) -> Dict[str, float]:
    """
    Intrinsic non-Abelian gauge wire holonomy (`||R_a R_b R_a^T R_b^T - I||_F`) paired with exact
    closed-word identity return cosine (`cos(R_word z, z)`).

    Goldilocks Non-Abelian Closure Index:
        G_hol = mean_comm_holonomy * max(0.0, mean_identity_loop_closure)
    Separates structured non-Abelian organs (`G_hol > 0`) from BOTH:
      - Empty (`R = I`) & Abelian (`SO(2)^k`): `mean_comm_holonomy == 0.0` -> `G_hol == 0.0`, AND
      - Random Haar negative controls: `mean_identity_loop_closure ~ 0.0` -> `G_hol ~ 0.0`!
    """
    keys = sorted(op_matrices.keys())
    I_d = np.eye(int(dim), dtype=np.float64)
    comm_hols: List[float] = []
    for i, a in enumerate(keys):
        Ra = op_matrices[a]
        for b in keys[i + 1 :]:
            Rb = op_matrices[b]
            hol = Ra @ Rb @ Ra.T @ Rb.T
            comm_hols.append(float(np.linalg.norm(hol - I_d, ord="fro")))
    mean_comm = float(np.mean(comm_hols)) if comm_hols else 0.0

    X = np.asarray(state_vecs_amb, dtype=np.float64)
    lc_vals: List[float] = []
    n_missing_op_steps = 0
    for word in closed_op_words:
        for z0 in X:
            z = _unit_vec(z0)
            z_init = z.copy()
            for op_id in word:
                if op_id in op_matrices:
                    z = op_matrices[op_id] @ z
                else:
                    n_missing_op_steps += 1
                    # Explicit identity fallback matching MetriplecticGaugeWire's R_bg = I
            lc_vals.append(float(np.dot(_unit_vec(z), z_init)))
    mean_lc = float(np.mean(lc_vals)) if lc_vals else 0.0
    g_hol = float(mean_comm * max(0.0, mean_lc))
    return {
        "mean_comm_holonomy": mean_comm,
        "mean_identity_loop_closure": mean_lc,
        "goldilocks_holonomy_closure_index": g_hol,
        "n_missing_op_steps": int(n_missing_op_steps),
    }


def calibrate_c3_prime_curvature_ruler(seed: int = 42003) -> Dict[str, Any]:
    """
    Explicit synthetic ruler calibration for `GoC v0.3` `C3'` discrete Levi–Civita triangle
    curvature (`c3_curvature.py`) under `center_renorm`.
    Reproduces `GoC v3.1`'s honest candor: radial sphere projection induces positive curvature
    on flat planes and cylinders, causing `C3'` to FAIL its flat-manifold ruler (`ruler_passed=False`)
    so it is candidly withheld from confirmatory verdicts!
    """
    rng = np.random.default_rng(int(seed))

    def _polar(M: np.ndarray) -> np.ndarray:
        u, _, vt = np.linalg.svd(M)
        return u @ vt

    def _tri_k(P: np.ndarray, k_nn: int = 20, max_tri: int = 2500, sd: int = 0) -> Dict[str, float]:
        r = np.random.default_rng(sd)
        tree = cKDTree(P)
        _, nbr = tree.query(P, k=k_nn + 1)
        nbr = nbr[:, 1:]
        T = np.empty((len(P), P.shape[1], 2), dtype=np.float64)
        for i in range(len(P)):
            Y = P[nbr[i]] - np.mean(P[nbr[i]], axis=0)
            _, _, vt = np.linalg.svd(Y, full_matrices=False)
            T[i] = vt[:2].T
        nbr_sets = [set(row) for row in nbr]
        tris = []
        for i in r.permutation(len(P)):
            js = nbr[i]
            for a in range(k_nn):
                j = js[a]
                for b in range(a + 1, k_nn):
                    l = js[b]
                    if l in nbr_sets[j] or j in nbr_sets[l]:
                        tris.append((i, j, l))
            if len(tris) >= 3 * max_tri:
                break
        tris_arr = np.asarray(tris, dtype=np.int64)
        if len(tris_arr) > max_tri:
            tris_arr = tris_arr[r.choice(len(tris_arr), max_tri, replace=False)]
        ang, area = [], []
        for i, j, l in tris_arr:
            H = _polar(T[i].T @ T[j]) @ _polar(T[j].T @ T[l]) @ _polar(T[l].T @ T[i])
            if np.linalg.det(H) > 0:
                a_v, b_v = P[j] - P[i], P[l] - P[i]
                ar = 0.5 * np.sqrt(max(float(a_v @ a_v) * float(b_v @ b_v) - float(a_v @ b_v) ** 2, 0.0))
                ang.append(float(abs(np.arctan2(H[1, 0], H[0, 0]))))
                area.append(float(ar))
        ang_a, area_a = np.asarray(ang), np.asarray(area)
        rho = float(spearmanr(area_a, ang_a).statistic)
        slope = float(theilslopes(ang_a[:600], area_a[:600])[0])
        return {"K_hat": slope, "spearman": rho}

    out: Dict[str, Any] = {}
    for idx_k, kind in enumerate(("sphere", "plane", "cylinder", "clifford")):
        n = 600
        if kind == "sphere":
            v = rng.standard_normal((n, 3))
            x = v / np.linalg.norm(v, axis=1, keepdims=True)
        elif kind == "plane":
            x = np.c_[rng.uniform(-2.0, 2.0, (n, 2)), np.zeros(n)]
        elif kind == "cylinder":
            a = rng.uniform(0.0, 2.0 * np.pi, n)
            x = np.c_[np.cos(a), np.sin(a), rng.uniform(-2.0, 2.0, n)]
        else:
            a, b = rng.uniform(0.0, 2.0 * np.pi, (2, n))
            x = np.c_[np.cos(a), np.sin(a), np.cos(b), np.sin(b)] / np.sqrt(2.0)
        q, _ = np.linalg.qr(rng.standard_normal((12, x.shape[1])))
        raw = x @ q.T + 0.02 * rng.standard_normal((n, 12))
        out[kind] = {
            "raw_frame": _tri_k(raw, sd=seed + 10 + idx_k),
            "center_renorm_frame": _tri_k(center_renorm(raw), sd=seed + 20 + idx_k),
        }
    # Flat-manifold ruler requires plane and cylinder under center_renorm to stay near 0 (|K_hat| < 0.25)
    flat_false_pos = (
        out["plane"]["center_renorm_frame"]["K_hat"] >= 0.25
        or out["cylinder"]["center_renorm_frame"]["K_hat"] >= 0.25
    )
    out["ruler_passed"] = bool(not flat_false_pos)
    out["status"] = "RULER_FAILED_WITHHELD_PER_GOC_V31" if flat_false_pos else "RULER_PASSED"
    return out


# ---------------------------------------------------------------------------
# 4. C4 Critical Poise & Susceptibility
# ---------------------------------------------------------------------------
def pas_sphere_prefix(states: np.ndarray) -> np.ndarray:
    u = states / (np.linalg.norm(states, axis=1, keepdims=True) + 1e-12)
    csum = np.cumsum(u, axis=0)
    counts = np.arange(1, len(u) + 1, dtype=np.float64)[:, None]
    return np.linalg.norm(csum / counts, axis=1)


def run_c4_poise_battery(
    states_centered: np.ndarray,
    pas_perturbed_runs: Sequence[np.ndarray],
    *,
    sigma: float = 0.05,
    n_shuffle: int = 20,
    saturation: float = 0.95,
    seed: int = 0,
) -> Dict[str, Any]:
    """`GoC v0.2` `C4` Lohe `PAS`, relative alignment vs. time-shuffled `q95`, saturation guard, & `chi(sigma)`."""
    rng = np.random.default_rng(int(seed))
    X = np.asarray(states_centered, dtype=np.float64)
    u = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    if float(np.std(X)) < 1e-10:
        return {
            "mean_pas_centered": 0.0,
            "adjacent_alignment": 1.0,
            "timeshuffle_q95": 1.0,
            "above_surrogate": False,
            "below_saturation": False,
            "pass_i": False,
            "susceptibility_chi": 0.0,
        }
    pas = pas_sphere_prefix(X)
    adj = float(np.mean(np.sum(u[:-1] * u[1:], axis=1)))
    surs = []
    for _ in range(int(n_shuffle)):
        perm = u[rng.permutation(len(u))]
        surs.append(float(np.mean(np.sum(perm[:-1] * perm[1:], axis=1))))
    q95 = float(np.percentile(surs, 95))
    chi = 0.0
    if len(pas_perturbed_runs) >= 2 and sigma > 0.0:
        arr = np.stack(pas_perturbed_runs, axis=0)
        chi = float(np.mean(np.var(arr, axis=0)) / (float(sigma) ** 2))
    return {
        "mean_pas_centered": float(np.mean(pas)),
        "adjacent_alignment": adj,
        "timeshuffle_q95": q95,
        "above_surrogate": bool(adj > q95),
        "below_saturation": bool(adj < float(saturation)),
        "pass_i": bool(adj > q95 and adj < float(saturation)),
        "susceptibility_chi": chi,
    }


# ---------------------------------------------------------------------------
# 5. C5 Self-Modeling: Pure-NumPy SVD GCV RidgeCV Unique Variance & Causal Steering
# ---------------------------------------------------------------------------
def svd_ridge_gcv_fit_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: Optional[np.ndarray] = None,
    *,
    alphas: np.ndarray = ALPHAS_GCV,
) -> Tuple[Optional[np.ndarray], np.ndarray, float]:
    """
    Closed-form pure-NumPy SVD Generalized Cross-Validation Ridge regression (ZERO `sklearn`!).
    Returns `(y_pred_te, w_raw_space, best_alpha)`.
    """
    X0 = np.asarray(X_tr, dtype=np.float64)
    y0 = np.asarray(y_tr, dtype=np.float64).ravel()
    mu = np.mean(X0, axis=0)
    sd = np.std(X0, axis=0) + 1e-9
    Xs = (X0 - mu) / sd
    ym = float(np.mean(y0))
    yc = y0 - ym
    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    uty = U.T @ yc
    n = float(len(yc))
    s2 = s * s
    best_gcv = np.inf
    best_a = float(alphas[0])
    for a in alphas:
        af = float(a)
        filt = s2 / (s2 + af)
        resid = yc - U @ (filt * uty)
        df = float(np.sum(filt))
        denom = max(1.0 - df / max(n, 1.0), 1e-6)
        gcv = float(np.mean(resid * resid)) / (denom * denom)
        if gcv < best_gcv:
            best_gcv = gcv
            best_a = af
    w_std = Vt.T @ ((s / (s2 + best_a)) * uty)
    w_raw = w_std / sd
    if X_te is None:
        return None, w_raw, best_a
    Xte_s = (np.asarray(X_te, dtype=np.float64) - mu) / sd
    return ym + Xte_s @ w_std, w_raw, best_a


def _r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    denom = float(np.sum((y - np.mean(y)) ** 2))
    if denom < 1e-12:
        return 0.0
    return float(1.0 - float(np.sum((y - yhat) ** 2)) / denom)


def _ar_lag_block(y: np.ndarray, lags: int) -> np.ndarray:
    T = len(y)
    out = np.full((T, int(lags)), np.nan, dtype=np.float64)
    for k in range(1, int(lags) + 1):
        out[k:, k - 1] = y[:-k]
    return out


def run_c5_self_access_battery(
    own: np.ndarray,
    other: np.ndarray,
    target: np.ndarray,
    ep_ids: np.ndarray,
    *,
    lags: int = 6,
    n_folds: int = 3,
    n_perm: int = 25,
    min_shift: int = 12,
    min_dr2: float = 0.01,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    `GoC v0.3` `C5(a)` unique-variance self-access test (`dR2 = R2(OWN + OTHER + AR) - R2(OTHER + AR)`)
    cross-validated by episode against within-episode circular-shift permutation nulls (pure NumPy!).
    """
    rng = np.random.default_rng(int(seed))
    ep_arr = np.asarray(ep_ids, dtype=np.int64)
    y_arr = np.asarray(target, dtype=np.float64).ravel()
    uniq_eps = np.unique(ep_arr)
    ar = np.concatenate([_ar_lag_block(y_arr[ep_arr == e], lags) for e in uniq_eps], axis=0)
    ok = np.isfinite(y_arr) & np.all(np.isfinite(ar), axis=1)
    Xo = np.asarray(own, dtype=np.float64)[ok]
    Xt = np.asarray(other, dtype=np.float64)[ok]
    Xa = ar[ok]
    yv = y_arr[ok]
    epv = ep_arr[ok]

    if float(np.std(yv)) < 1e-10 or len(yv) < 20:
        return {
            "R2_full": 0.0,
            "R2_base": 0.0,
            "dR2": 0.0,
            "null_mean": 0.0,
            "null_p95": 0.0,
            "p_perm": 1.0,
            "pass_a": False,
            "probe_w": np.zeros(own.shape[1], dtype=np.float64),
            "probe_proj_sd": 0.0,
        }

    groups = [g for g in np.array_split(np.unique(epv), int(n_folds)) if len(g)]

    def _cv_dr2(own_mat: np.ndarray) -> Tuple[float, float, float]:
        yt_l, yf_l, yb_l = [], [], []
        for g in groups:
            te = np.isin(epv, g)
            tr = ~te
            base_tr = np.c_[Xt[tr], Xa[tr]]
            base_te = np.c_[Xt[te], Xa[te]]
            full_tr = np.c_[own_mat[tr], base_tr]
            full_te = np.c_[own_mat[te], base_te]
            pf, _, _ = svd_ridge_gcv_fit_predict(full_tr, yv[tr], full_te)
            pb, _, _ = svd_ridge_gcv_fit_predict(base_tr, yv[tr], base_te)
            assert pf is not None and pb is not None
            yt_l.append(yv[te])
            yf_l.append(pf)
            yb_l.append(pb)
        yt = np.concatenate(yt_l)
        rf = _r2_score(yt, np.concatenate(yf_l))
        rb = _r2_score(yt, np.concatenate(yb_l))
        return rf, rb, rf - rb

    rf, rb, dr2 = _cv_dr2(Xo)
    nulls: List[float] = []
    for _ in range(int(n_perm)):
        X_sh = Xo.copy()
        for e in np.unique(epv):
            m = epv == e
            ne = int(np.sum(m))
            lo = min(int(min_shift), max(1, ne // 4))
            hi = max(lo + 1, ne - lo)
            sft = int(rng.integers(lo, hi))
            X_sh[m] = np.roll(Xo[m], sft, axis=0)
        nulls.append(_cv_dr2(X_sh)[2])
    null_arr = np.asarray(nulls, dtype=np.float64)
    p95 = float(np.percentile(null_arr, 95))
    p_perm = float((1 + int(np.sum(null_arr >= dr2))) / (1 + len(null_arr)))

    # Fit OWN-only probe direction w for C5(b) causal steering
    _, w_raw, _ = svd_ridge_gcv_fit_predict(Xo, yv, None)
    wn = float(np.linalg.norm(w_raw))
    w_unit = w_raw / wn if wn > 1e-12 else np.zeros_like(w_raw)
    proj_sd = float(np.std((Xo - np.mean(Xo, axis=0)) @ w_unit)) if wn > 1e-12 else 0.0

    return {
        "R2_full": float(rf),
        "R2_base": float(rb),
        "dR2": float(dr2),
        "null_mean": float(np.mean(null_arr)),
        "null_p95": p95,
        "p_perm": p_perm,
        "pass_a": bool(dr2 > p95 and p_perm <= 0.05 and dr2 >= float(min_dr2)),
        "probe_w": w_unit,
        "probe_proj_sd": proj_sd,
    }


def sample_cov_matched_directions(
    own: np.ndarray,
    n_dirs: int,
    seed: int = 0,
) -> List[Tuple[np.ndarray, float]]:
    """Draw `n_dirs` random unit directions from `N(0, Cov(own))` with their empirical projected SD (`c5_reflexivity.py`)."""
    rng = np.random.default_rng(int(seed))
    X = np.asarray(own, dtype=np.float64)
    Xc = X - np.mean(X, axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / max(len(Xc), 1)
    lam, V = np.linalg.eigh(cov)
    root = V * np.sqrt(np.clip(lam, 0.0, None))
    dirs: List[Tuple[np.ndarray, float]] = []
    for _ in range(int(n_dirs)):
        d = root @ rng.standard_normal(len(lam))
        dn = float(np.linalg.norm(d))
        if dn < 1e-12:
            d = np.zeros(len(lam), dtype=np.float64)
            d[0] = 1.0
            sd_d = 0.0
        else:
            d = d / dn
            sd_d = float(np.std(Xc @ d))
        dirs.append((d, sd_d))
    return dirs
