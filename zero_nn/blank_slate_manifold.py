"""
Sprint 7 Lane 1B (`H5`) — Blank-Slate Co-Evolving ZeroNN Manifold (`zero_nn.blank_slate_manifold`).

Core Philosophy:
  "No AI, No Neural Networks — All Physics, Math & Geometry — Always a Living Lattice (dK/dt != 0, dA/dt != 0, dU/dt != 0)."

Key Geometric Principle (Curing the #1 Trap of Blank-Slate Language Growth):
  - Starts 100% EMPTY (`0` words, strictly randomized opaque token IDs initialized isotropically
    on first reveal; ZERO pre-settled corpus anchors or semantic cheats).
  - Keeps 1-hop sequential order strictly inside directed operators `(W_dir, A_seq, U_site)`
    (living skew-symmetric chiral lag `A` + Polar-Procrustes `O(D)` site transport `U_site`),
    NEVER pulling adjacent tokens' coordinates `z_u, z_v` together!
  - Evolves word coordinates `z_w in S^{D-1}` exclusively via **2-hop shared-context resonance**
    (`S^(2)_uv = 0.5 * (<l_u, l_v> + <r_u, r_v>)`), driving living `CliffordCLR` couplings `K`
    (`bessel_ratio_u1_vec`) + Fiedler connectivity scaffolding for low-degree newly born tokens +
    coordinate-free Burg angular dispersion (`P_word = (alpha I + Z^T Z / V)^{-1}`) via exact
    geodesic `sphere_exp_map` settling.
  - Strictly prospective: `predict_next_distribution` commits predictions BEFORE revealing the
    next token; `sleep_consolidate` replays ONLY previously witnessed external FoldCore episodes
    (strict zero-credit `ReafferentCut`).
  - Exact `O(D)` + improper-reflection (`det(Q) = -1`) frame covariance across birth, online
    settling, sleep consolidation, and prospective prediction.

Runtime Purity:
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL libraries, ZERO `pickle`, ZERO bare `assert`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from zero_nn.living_perturbation_sensor import (
    bessel_ratio_u1_vec,
    sphere_exp_map,
)

__all__ = [
    "BlankSlateManifoldConfig",
    "ProspectivePrediction",
    "BlankSlateCoEvolvingManifold",
]

_EPS: float = 1e-12


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def _check_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be bool, got {type(val).__name__}")
    return bool(val)


def _check_int(val: Any, name: str, *, lo: int, hi: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be int, got {type(val).__name__}")
    iv = int(val)
    if iv < lo or iv > hi:
        raise ValueError(f"{name}={iv} out of bounds [{lo}, {hi}]")
    return iv


def _check_float(val: Any, name: str, *, lo: float, hi: float) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be real scalar, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv) or fv < lo or fv > hi:
        raise ValueError(f"{name}={fv} out of finite bounds [{lo}, {hi}]")
    return fv


def _check_orth_matrix(Q: Any, dim: int, name: str = "Q") -> np.ndarray:
    qm = np.asarray(Q, dtype=np.float64)
    _require(qm.ndim == 2 and qm.shape == (dim, dim), f"{name} shape {qm.shape} != ({dim}, {dim})")
    _require(bool(np.all(np.isfinite(qm))), f"{name} contains non-finite values")
    orth_err = float(np.linalg.norm(qm.T @ qm - np.eye(dim), ord="fro"))
    _require(orth_err <= 1e-8, f"{name} must be orthogonal, got ||Q^T Q - I||_F = {orth_err:.3e}")
    return np.ascontiguousarray(qm, dtype=np.float64)


def _polar_orth(M: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """
    Unique, sign-invariant, `O(D)` + improper-reflection covariant polar projection onto `O(D)`:
      `M_reg = M + reg * I`, `M_reg = U S V^T -> Polar(M_reg) = U V^T`.
    Because `Q (M + reg I) Q^T = Q M Q^T + reg I`, `Polar(Q M Q^T) == Q Polar(M) Q^T` to float64 precision.
    """
    d = M.shape[0]
    m_reg = M + float(reg) * np.eye(d, dtype=np.float64)
    u, _, vt = np.linalg.svd(m_reg, full_matrices=True)
    return np.ascontiguousarray(u @ vt, dtype=np.float64)


@dataclass(frozen=True)
class BlankSlateManifoldConfig:
    """Configuration for the H5 blank-slate co-evolving manifold."""

    dim: int = 12
    context_mode: str = "two_hop_resonance"  # "two_hop_resonance" | "one_hop_adjacency"
    # Living CliffordCLR coupling plasticity (`dK/dt != 0`)
    eta_k: float = 0.65
    r_coord: float = 4.0
    c_crit: float = 0.25
    k_nuc: float = 0.40
    k_cap: float = 3.0
    # Fiedler connectivity scaffolding for newly born / low-degree words
    fiedler_scaffold_gain: float = 0.45
    fiedler_degree_floor: float = 0.80
    # Coordinate-free Burg angular dispersion & geodesic settling
    alpha_burg: float = 0.25
    beta_burg: float = 0.65
    dt_settle: float = 0.12
    settle_steps_per_episode: int = 6
    sleep_settle_steps: int = 14
    max_step_angle: float = 0.25
    # Living directed chiral lag A & orthogonal transport U_site
    eta_a: float = 0.35
    gamma_a: float = 0.02
    trans_decay: float = 0.995
    transport_decay: float = 0.985
    # Prospective neighborhood-transfer readout parameters
    geo_transfer_temp: float = 5.0
    geo_transfer_weight: float = 0.72
    transport_align_weight: float = 0.28
    chiral_readout_weight: float = 0.35
    smoothing_prior: float = 0.02
    # Clean ablation toggles
    freeze_manifold: bool = False
    freeze_bonds: bool = False
    use_fiedler_scaffold: bool = True
    use_burg_dispersion: bool = True

    def __post_init__(self) -> None:
        _check_int(self.dim, "dim", lo=3, hi=64)
        _require(
            self.context_mode in ("two_hop_resonance", "one_hop_adjacency"),
            f"Unknown context_mode '{self.context_mode}'",
        )
        _check_float(self.eta_k, "eta_k", lo=0.0, hi=5.0)
        _check_float(self.r_coord, "r_coord", lo=0.5, hi=100.0)
        _check_float(self.c_crit, "c_crit", lo=0.0, hi=1.0)
        _check_float(self.k_nuc, "k_nuc", lo=0.0, hi=5.0)
        _check_float(self.k_cap, "k_cap", lo=0.1, hi=20.0)
        _check_float(self.fiedler_scaffold_gain, "fiedler_scaffold_gain", lo=0.0, hi=5.0)
        _check_float(self.fiedler_degree_floor, "fiedler_degree_floor", lo=0.0, hi=10.0)
        _check_float(self.alpha_burg, "alpha_burg", lo=1e-3, hi=10.0)
        _check_float(self.beta_burg, "beta_burg", lo=0.0, hi=5.0)
        _check_float(self.dt_settle, "dt_settle", lo=1e-3, hi=0.5)
        _check_int(self.settle_steps_per_episode, "settle_steps_per_episode", lo=0, hi=100)
        _check_int(self.sleep_settle_steps, "sleep_settle_steps", lo=0, hi=200)
        _check_float(self.max_step_angle, "max_step_angle", lo=0.01, hi=1.0)
        _check_float(self.eta_a, "eta_a", lo=0.0, hi=5.0)
        _check_float(self.gamma_a, "gamma_a", lo=0.0, hi=1.0)
        _check_float(self.trans_decay, "trans_decay", lo=0.5, hi=1.0)
        _check_float(self.transport_decay, "transport_decay", lo=0.5, hi=1.0)
        _check_float(self.geo_transfer_temp, "geo_transfer_temp", lo=0.1, hi=50.0)
        _check_float(self.geo_transfer_weight, "geo_transfer_weight", lo=0.0, hi=5.0)
        _check_float(self.transport_align_weight, "transport_align_weight", lo=0.0, hi=5.0)
        _check_float(self.chiral_readout_weight, "chiral_readout_weight", lo=0.0, hi=5.0)
        _check_float(self.smoothing_prior, "smoothing_prior", lo=1e-6, hi=1.0)
        _check_bool(self.freeze_manifold, "freeze_manifold")
        _check_bool(self.freeze_bonds, "freeze_bonds")
        _check_bool(self.use_fiedler_scaffold, "use_fiedler_scaffold")
        _check_bool(self.use_burg_dispersion, "use_burg_dispersion")


@dataclass(frozen=True)
class ProspectivePrediction:
    """Strictly pre-reveal next-token distribution from the blank-slate co-evolving manifold."""

    probs_by_token: dict[str, float]
    top_token: Optional[str]
    true_token_prob: Optional[float]
    nll: Optional[float]
    used_geometric_transfer: bool


class BlankSlateCoEvolvingManifold:
    """
    Empty-at-tick-0 living language manifold co-evolving word geometry `Z in (S^{D-1})^V`,
    living 2-hop `CliffordCLR` couplings `K`, living chiral lag bonds `A`, local orthogonal
    transport operators `U_site in O(D)`, and a FoldCore witnessed-episode archive.
    """

    def __init__(
        self,
        *,
        config: Optional[BlankSlateManifoldConfig] = None,
        seed: int = 0,
    ) -> None:
        self.config = BlankSlateManifoldConfig() if config is None else config
        self.dim = int(self.config.dim)
        self._birth_rng = np.random.default_rng(_check_int(seed, "seed", lo=0, hi=2**31 - 1))
        # Accumulated orthogonal coordinate frame Q in O(D) (`det = +/-1`) so pathwise covariance
        # holds identically BEFORE, BETWEEN, and AFTER new token births!
        self._frame_Q: np.ndarray = np.eye(self.dim, dtype=np.float64)

        # Strictly empty at tick 0!
        self.tokens: list[str] = []
        self.tok2idx: dict[str, int] = {}
        self.Z: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.K: np.ndarray = np.zeros((0, 0), dtype=np.float64)  # living 2-hop CLR couplings
        self.A: np.ndarray = np.zeros((0, 0), dtype=np.float64)  # living skew-symmetric chiral lag
        self.W_dir: np.ndarray = np.zeros((0, 0), dtype=np.float64)  # 1-hop directed transition weights
        self.M_site: list[np.ndarray] = []  # per-token (D, D) directional transport accumulators
        self.U_site: list[np.ndarray] = []  # per-token polar O(D) transport operators
        self.M_global: np.ndarray = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.U_global: np.ndarray = np.eye(self.dim, dtype=np.float64)
        self.foldcore_episodes: list[tuple[str, ...]] = []  # witnessed external episodes ONLY
        self.total_tokens_seen: int = 0
        self.total_settle_ticks: int = 0
        self.total_sleep_cycles: int = 0

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def _register_token_if_new(self, token: str) -> int:
        if token in self.tok2idx:
            return self.tok2idx[token]
        idx = len(self.tokens)
        self.tokens.append(str(token))
        self.tok2idx[str(token)] = idx

        # Strictly uninformative isotropic random unit vector on S^{D-1} transformed through the
        # active coordinate frame `_frame_Q` (pathwise O(D) + det=-1 covariance across mid-stream births!)
        v = self._birth_rng.standard_normal(self.dim)
        nrm = float(np.linalg.norm(v))
        while nrm <= _EPS:
            v = self._birth_rng.standard_normal(self.dim)
            nrm = float(np.linalg.norm(v))
        z_new = ((v / nrm) @ self._frame_Q.T)[None, :]

        if idx == 0:
            self.Z = np.ascontiguousarray(z_new, dtype=np.float64)
            self.K = np.zeros((1, 1), dtype=np.float64)
            self.A = np.zeros((1, 1), dtype=np.float64)
            self.W_dir = np.zeros((1, 1), dtype=np.float64)
        else:
            self.Z = np.ascontiguousarray(np.vstack([self.Z, z_new]), dtype=np.float64)
            n1 = idx + 1
            for attr in ("K", "A", "W_dir"):
                old = getattr(self, attr)
                grown = np.zeros((n1, n1), dtype=np.float64)
                grown[:idx, :idx] = old
                setattr(self, attr, grown)

        self.M_site.append(np.zeros((self.dim, self.dim), dtype=np.float64))
        self.U_site.append(np.eye(self.dim, dtype=np.float64))
        return idx

    def apply_orthogonal_frame(self, Q: Sequence[Sequence[float]] | np.ndarray) -> None:
        """
        Exact `O(D)` + improper-reflection (`det(Q) = -1`) frame transform on all geometric state
        AND accumulated birth frame `_frame_Q` (pathwise covariant before, between, and after births).
        Relational matrices (`K`, `A`, `W_dir`) stay invariant; coordinates transform as `Z @ Q.T`;
        transport operators transform covariantly as `Q @ U @ Q.T`.
        """
        qm = _check_orth_matrix(Q, self.dim, "Q")
        self._frame_Q = np.ascontiguousarray(qm @ self._frame_Q, dtype=np.float64)
        if self.vocab_size > 0:
            self.Z = np.ascontiguousarray(self.Z @ qm.T, dtype=np.float64)
            self.M_site = [np.ascontiguousarray(qm @ m @ qm.T, dtype=np.float64) for m in self.M_site]
            self.U_site = [np.ascontiguousarray(qm @ u @ qm.T, dtype=np.float64) for u in self.U_site]
        self.M_global = np.ascontiguousarray(qm @ self.M_global @ qm.T, dtype=np.float64)
        self.U_global = np.ascontiguousarray(qm @ self.U_global @ qm.T, dtype=np.float64)

    def state_digest(self) -> str:
        """Deterministic SHA-256 digest of all manifold & coupling state for 0-mutation checks."""
        h = hashlib.sha256()
        h.update(",".join(self.tokens).encode("utf-8"))
        for arr in (self._frame_Q, self.Z, self.K, self.A, self.W_dir, self.M_global, self.U_global):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        for m, u in zip(self.M_site, self.U_site):
            h.update(np.ascontiguousarray(m, dtype=np.float64).tobytes())
            h.update(np.ascontiguousarray(u, dtype=np.float64).tobytes())
        return h.hexdigest()

    def clone_with_replaced_geometry(self, Z_new: Sequence[Sequence[float]] | np.ndarray) -> "BlankSlateCoEvolvingManifold":
        """
        Create an isolated read-only clone holding the EXACT same vocabulary, decayed `W_dir`,
        and living chiral `A`, while replacing ONLY word coordinates `Z` with `Z_new` and refreshing
        transport operators `(M_site, U_site, M_global, U_global)`. Enables strictly matched-head
        comparison against spectral SVD embeddings (zero prediction-head discrepancy!).
        """
        z_arr = np.asarray(Z_new, dtype=np.float64)
        _require(z_arr.ndim == 2 and z_arr.shape == (self.vocab_size, self.dim), "Z_new shape mismatch")
        _require(bool(np.all(np.isfinite(z_arr))), "Z_new contains non-finite values")
        out = BlankSlateCoEvolvingManifold(config=self.config, seed=0)
        out._frame_Q = self._frame_Q.copy()
        out.tokens = list(self.tokens)
        out.tok2idx = dict(self.tok2idx)
        out.Z = np.ascontiguousarray(z_arr, dtype=np.float64)
        out.K = self.K.copy()
        out.A = self.A.copy()
        out.W_dir = self.W_dir.copy()
        out.M_site = [np.zeros((self.dim, self.dim), dtype=np.float64) for _ in range(self.vocab_size)]
        out.U_site = [np.eye(self.dim, dtype=np.float64) for _ in range(self.vocab_size)]
        out.foldcore_episodes = list(self.foldcore_episodes)
        out.total_tokens_seen = int(self.total_tokens_seen)
        out.total_settle_ticks = int(self.total_settle_ticks)
        out.total_sleep_cycles = int(self.total_sleep_cycles)
        out._refresh_transport_operators()
        return out

    def coherence_capital(self) -> dict[str, float]:
        """
        Compute live geometric Coherence Capital diagnostics (`I_phi`, participation ratio `PR`,
        `C_0.5 = max(I_phi, 0) * sqrt(PR)`, bond norms) strictly distinct from predictive accuracy.
        """
        V = self.vocab_size
        if V <= 1:
            return {"i_phi": 0.0, "participation_ratio": 0.0, "coherence_capital_p05": 0.0, "k_frob": 0.0, "a_frob": 0.0}
        gram = self.Z @ self.Z.T
        tr_g = float(np.trace(gram))
        frob_sq = float(np.sum(gram * gram))
        pr = (tr_g * tr_g) / max(frob_sq, _EPS)
        k_sum = float(np.sum(self.K))
        if k_sum > _EPS:
            i_phi = float(np.sum(self.K * gram)) / k_sum
        else:
            off = ~np.eye(V, dtype=bool)
            i_phi = float(np.mean(gram[off]))
        return {
            "i_phi": float(i_phi),
            "participation_ratio": float(pr),
            "coherence_capital_p05": float(max(i_phi, 0.0) * math.sqrt(max(pr, 0.0))),
            "k_frob": float(np.linalg.norm(self.K, ord="fro")),
            "a_frob": float(np.linalg.norm(self.A, ord="fro")),
        }

    def _compute_context_resonance_matrix(self) -> np.ndarray:
        """
        Coordinate-free relational target affinity matrix `S in [0, 1]^{V x V}`:
          - `two_hop_resonance`: `0.5 * (<l_u, l_v> + <r_u, r_v>)` from incoming & outgoing
            1-hop context distributions (clusters interchangeable synonyms, separates adjacent roles!).
          - `one_hop_adjacency` (trap ablation): normalized symmetric 1-hop co-occurrence directly!
        """
        V = self.vocab_size
        if V <= 1:
            return np.zeros((V, V), dtype=np.float64)
        W = self.W_dir
        if self.config.context_mode == "one_hop_adjacency":
            sym = 0.5 * (W + W.T)
            deg = np.sum(sym, axis=1)
            inv_s = np.where(deg > _EPS, 1.0 / np.sqrt(np.maximum(deg, _EPS)), 0.0)
            S = (sym * inv_s[:, None]) * inv_s[None, :]
            S = np.clip(S, 0.0, 1.0)
            np.fill_diagonal(S, 0.0)
            return np.ascontiguousarray(0.5 * (S + S.T), dtype=np.float64)

        # Exact 2-hop shared-context resonance (left context l_u + right context r_u)
        row_n = np.linalg.norm(W, axis=1, keepdims=True)
        col_n = np.linalg.norm(W, axis=0, keepdims=True)
        R_hat = np.where(row_n > _EPS, W / np.maximum(row_n, _EPS), 0.0)  # (V, V): right context of row u
        L_hat = np.where(col_n > _EPS, W / np.maximum(col_n, _EPS), 0.0).T  # (V, V): left context of col u
        sim_r = R_hat @ R_hat.T
        sim_l = L_hat @ L_hat.T
        has_r = (row_n[:, 0] > _EPS).astype(np.float64)
        has_l = (col_n[0, :] > _EPS).astype(np.float64)
        pair_r = np.outer(has_r, has_r)
        pair_l = np.outer(has_l, has_l)
        denom = pair_r + pair_l
        S = np.where(denom > 0.0, (pair_r * sim_r + pair_l * sim_l) / np.maximum(denom, 1.0), 0.0)
        S = np.clip(S, 0.0, 1.0)
        np.fill_diagonal(S, 0.0)
        return np.ascontiguousarray(0.5 * (S + S.T), dtype=np.float64)

    def _refresh_transport_operators(self) -> None:
        """
        Recompute coordinate-free directional transport accumulators `M_site` & `M_global`
        in the CURRENT settled manifold coordinates `Z` (`M_site[u] = sum_v W_dir[u,v] z_v z_u^T`,
        `M_global = Z^T W_dir^T Z`) and update their exact `O(D)` + improper-reflection covariant
        polar projections `U_site`, `U_global`.
        """
        V = self.vocab_size
        if V == 0:
            return
        # Current-frame directional target centroids: target_sum[u] = sum_v W_dir[u, v] * Z[v]
        target_sum = self.W_dir @ self.Z  # (V, D)
        for i in range(V):
            m_i = np.outer(target_sum[i], self.Z[i])
            self.M_site[i] = np.ascontiguousarray(m_i, dtype=np.float64)
            self.U_site[i] = _polar_orth(m_i, reg=1e-4)
        self.M_global = np.ascontiguousarray(target_sum.T @ self.Z, dtype=np.float64)
        self.U_global = _polar_orth(self.M_global, reg=1e-4)

    def settle_shared_context(self, n_steps: int) -> dict[str, float]:
        """
        True ZeroNN shared-context geodesic settling (`dK/dt != 0`, `dZ/dt != 0` via `sphere_exp_map`):
          1. Compute coordinate-free context resonance `S` (`two_hop_resonance` or `one_hop_adjacency`).
          2. Update living `CliffordCLR` couplings `K` (`bessel_ratio_u1_vec`, unless `freeze_bonds=True`).
          3. Apply Fiedler connectivity scaffolding for low-degree newly born words (`deg < d_floor`).
          4. Compute coordinate-free Burg angular dispersion `P_word = (alpha I + Z^T Z / V)^{-1}`.
          5. Advance `Z` on `(S^{D-1})^V` via exact `sphere_exp_map` (unless `freeze_manifold=True`).
        """
        steps_v = _check_int(n_steps, "n_steps", lo=0, hi=500)
        V = self.vocab_size
        if steps_v == 0 or V <= 1:
            return {"steps": 0.0, "max_tangent": 0.0, "mean_k": 0.0}

        cfg = self.config
        S_ctx = self._compute_context_resonance_matrix()
        dt = float(cfg.dt_settle)
        max_tan = 0.0

        for _ in range(steps_v):
            G_zz = self.Z @ self.Z.T
            if not cfg.freeze_bonds:
                # Alignment-coupled CliffordCLR driven by shared-context resonance S_ctx
                c_mat = np.clip(S_ctx * (0.55 + 0.45 * np.maximum(G_zz, 0.0)), 0.0, 1.0)
                np.fill_diagonal(c_mat, 0.0)
                r_u1 = bessel_ratio_u1_vec(self.K)
                nuc = float(cfg.k_nuc) * np.maximum(c_mat - float(cfg.c_crit), 0.0)
                dK = float(cfg.eta_k) * (c_mat * r_u1 - (2.0 / float(cfg.r_coord)) * self.K + nuc)
                K_next = np.clip(self.K + dt * dK, 0.0, float(cfg.k_cap))
                K_next = 0.5 * (K_next + K_next.T)
                np.fill_diagonal(K_next, 0.0)
                self.K = np.ascontiguousarray(K_next, dtype=np.float64)

            if not cfg.freeze_manifold:
                # Fiedler connectivity scaffolding: softly connect low-degree newly born words to their
                # top shared-context peers until living CLR bonds mature (`MetricPawAscent` principle!).
                # Strictly disabled when `freeze_bonds=True` so bond-freeze ablations freeze ALL bond growth!
                if (not cfg.freeze_bonds) and cfg.use_fiedler_scaffold:
                    deg = np.sum(self.K, axis=1)
                    deficit = np.maximum(0.0, float(cfg.fiedler_degree_floor) - deg) / max(float(cfg.fiedler_degree_floor), _EPS)
                    scaf_gate = np.maximum(deficit[:, None], deficit[None, :])
                    K_scaf = float(cfg.fiedler_scaffold_gain) * scaf_gate * S_ctx
                    K_scaf = 0.5 * (K_scaf + K_scaf.T)
                    np.fill_diagonal(K_scaf, 0.0)
                else:
                    K_scaf = np.zeros_like(self.K)

                K_eff = self.K + K_scaf
                # Row-normalized attractive pull toward shared-context peers
                deg_eff = np.sum(K_eff, axis=1, keepdims=True)
                raw_attr = (K_eff @ self.Z) / (deg_eff + 0.5)
                F_attr = raw_attr - np.sum(raw_attr * self.Z, axis=1, keepdims=True) * self.Z

                # Coordinate-free Burg angular dispersion (keeps distinct grammatical roles well separated!)
                if cfg.use_burg_dispersion:
                    cov = float(cfg.alpha_burg) * np.eye(self.dim, dtype=np.float64) + (self.Z.T @ self.Z) / float(V)
                    P_word = np.linalg.inv(cov)
                    raw_burg = self.Z @ P_word
                    F_burg = float(cfg.beta_burg) * (
                        raw_burg - np.sum(raw_burg * self.Z, axis=1, keepdims=True) * self.Z
                    )
                else:
                    F_burg = np.zeros_like(self.Z)

                F_tot = F_attr + F_burg
                max_tan = float(np.max(np.linalg.norm(F_tot, axis=1)))
                Z_next, _, _ = sphere_exp_map(self.Z, F_tot, dt, max_angle=float(cfg.max_step_angle))
                self.Z = np.ascontiguousarray(Z_next, dtype=np.float64)

            self.total_settle_ticks += 1

        # Refresh O(D) site transport operators in the updated manifold coordinates
        self._refresh_transport_operators()
        return {
            "steps": float(steps_v),
            "max_tangent": max_tan,
            "mean_k": float(np.mean(self.K)) if V > 1 else 0.0,
        }

    def predict_next_distribution(
        self,
        prev_token: str,
        *,
        true_next_token: Optional[str] = None,
    ) -> ProspectivePrediction:
        """
        Strictly prospective pre-reveal next-token distribution (`0`-bit state mutation!).
        Combines:
          1. Geometric manifold transfer over the emergent 2-hop neighborhood of `prev_token`
             (`w_j ~ exp(tau * <z_prev, z_j>)`) applied to directed transitions & living chiral `A`,
             allowing unseen synonym substitutions to transfer immediately!
          2. Coordinate-free Polar `O(D)` neighborhood transport alignment `<U_ctx z_prev, z_v>`.
        """
        V = self.vocab_size
        if V == 0:
            return ProspectivePrediction({}, None, None, None, False)

        cfg = self.config
        if prev_token not in self.tok2idx:
            # Uniform over known vocabulary if context token is unseen
            p_unif = 1.0 / float(V)
            probs = {tok: p_unif for tok in self.tokens}
            top_tok = self.tokens[0]
            tp = probs.get(true_next_token, 0.0) if true_next_token is not None else None
            nll = -math.log(max(tp, 1e-12)) if tp is not None else None
            return ProspectivePrediction(probs, top_tok, tp, nll, False)

        u = self.tok2idx[prev_token]
        z_u = self.Z[u]
        cos_u = self.Z @ z_u  # (V,) — strictly O(D) + reflection invariant!

        # Soft geometric neighborhood on the emergent manifold (shares transitions across 2-hop synonyms!)
        logits_nb = float(cfg.geo_transfer_temp) * (cos_u - float(np.max(cos_u)))
        w_nb = np.exp(logits_nb)
        # Weight by outgoing evidence so uninformative zero-out-degree tokens don't dilute transfer
        out_mass = np.sum(self.W_dir, axis=1)
        w_eff = w_nb * (out_mass > _EPS).astype(np.float64)
        w_sum = float(np.sum(w_eff))
        if w_sum > _EPS:
            w_norm = w_eff / w_sum
            row_sums = np.maximum(out_mass, _EPS)
            P_dir = self.W_dir / row_sums[:, None]  # (V, V) row-normalized outgoing probabilities
            # Positive chiral lag boost (A[v, j] > 0 means j -> v directional arrow!).
            # Normalized fallback: rows without positive chiral mass fall back cleanly to P_dir
            # so disabling chiral bonds never drops probability mass or distorts the 0.72/0.28 mix!
            chiral_pos = np.maximum(self.A.T, 0.0)  # chiral_pos[j, v] = max(A[v, j], 0)
            c_sums = np.sum(chiral_pos, axis=1, keepdims=True)
            has_chi = c_sums > _EPS
            P_chi = np.where(has_chi, chiral_pos / np.maximum(c_sums, _EPS), P_dir)
            P_comb = np.where(
                has_chi,
                (1.0 - float(cfg.chiral_readout_weight)) * P_dir + float(cfg.chiral_readout_weight) * P_chi,
                P_dir,
            )
            trans_probs = w_norm @ P_comb  # (V,)

            # Neighborhood-pooled coordinate-free O(D) transport prediction
            M_ctx = np.zeros((self.dim, self.dim), dtype=np.float64)
            for j in range(V):
                if w_norm[j] > 1e-6:
                    M_ctx += float(w_norm[j]) * self.M_site[j]
            U_ctx = _polar_orth(M_ctx, reg=1e-4)
            z_pred = U_ctx @ z_u
            align_scores = self.Z @ z_pred  # (V,) — strictly O(D) + reflection invariant!
            align_shift = 4.0 * (align_scores - float(np.max(align_scores)))
            align_probs = np.exp(align_shift)
            align_probs /= float(np.sum(align_probs))

            mix = float(cfg.geo_transfer_weight) * trans_probs + float(cfg.transport_align_weight) * align_probs
            used_geo = True
        else:
            mix = np.full(V, 1.0 / float(V), dtype=np.float64)
            used_geo = False

        # Smooth strictly positive probability distribution
        sm = float(cfg.smoothing_prior)
        p_vec = (1.0 - sm) * (mix / max(float(np.sum(mix)), _EPS)) + sm / float(V)
        p_vec /= float(np.sum(p_vec))

        probs = {self.tokens[i]: float(p_vec[i]) for i in range(V)}
        # Deterministic tie-break by token string order (O(D) invariant)
        top_idx = min(range(V), key=lambda i: (-float(p_vec[i]), self.tokens[i]))
        top_tok = self.tokens[top_idx]

        if true_next_token is not None:
            tp = float(probs.get(true_next_token, sm / float(V + 1)))
            nll = -math.log(max(tp, 1e-12))
        else:
            tp = None
            nll = None

        return ProspectivePrediction(
            probs_by_token=probs,
            top_token=top_tok,
            true_token_prob=tp,
            nll=nll,
            used_geometric_transfer=used_geo,
        )

    def _observe_transition(self, u: int, v: int, *, weight: float = 1.0) -> None:
        cfg = self.config
        self.W_dir *= float(cfg.trans_decay)
        self.W_dir[u, v] += float(weight)

        if not cfg.freeze_bonds:
            # Living skew-symmetric chiral lag bond: A[v, u] > 0 encodes u -> v temporal arrow!
            self.A *= (1.0 - float(cfg.gamma_a))
            self.A[v, u] += float(cfg.eta_a) * float(weight)
            self.A[u, v] -= float(cfg.eta_a) * float(weight)
            self.A = np.ascontiguousarray(0.5 * (self.A - self.A.T), dtype=np.float64)
            np.fill_diagonal(self.A, 0.0)

        # Update coordinate-free directional outer-product accumulator (covariant as Q M Q^T!)
        outer = float(weight) * np.outer(self.Z[v], self.Z[u])
        self.M_site[u] = float(cfg.transport_decay) * self.M_site[u] + outer
        self.M_global = float(cfg.transport_decay) * self.M_global + outer

    def observe_episode(
        self,
        tokens: Sequence[str],
        *,
        record_in_foldcore: bool = True,
        settle: bool = True,
    ) -> dict[str, Any]:
        """
        Observe one external episode strictly prospectively:
          - Predicts each token `tokens[t]` from `tokens[t-1]` BEFORE revealing `tokens[t]`!
          - Registers newly revealed tokens isotropically on first sight (zero prior clues).
          - Updates 1-hop directed `(W_dir, A, M_site)` and runs shared-context geodesic settling.
        """
        _require(len(tokens) >= 2, "Episode must contain at least 2 tokens")
        ep = tuple(str(t) for t in tokens)

        hits = 0
        n_scored = 0
        nlls: list[float] = []

        # First token arrives
        prev_tok = ep[0]
        prev_idx = self._register_token_if_new(prev_tok)
        self.total_tokens_seen += 1

        for next_tok in ep[1:]:
            # 1. STRICT PROSPECTIVE PREDICTION BEFORE REVEAL
            if next_tok in self.tok2idx:
                pred = self.predict_next_distribution(prev_tok, true_next_token=next_tok)
                if pred.top_token == next_tok:
                    hits += 1
                if pred.nll is not None:
                    nlls.append(pred.nll)
                n_scored += 1

            # 2. REVEAL & UPDATE DIRECTED STATE
            next_idx = self._register_token_if_new(next_tok)
            self._observe_transition(prev_idx, next_idx, weight=1.0)
            prev_tok = next_tok
            prev_idx = next_idx
            self.total_tokens_seen += 1

        if record_in_foldcore:
            self.foldcore_episodes.append(ep)

        settle_info = (
            self.settle_shared_context(self.config.settle_steps_per_episode)
            if settle
            else {"steps": 0.0, "max_tangent": 0.0, "mean_k": 0.0}
        )
        return {
            "n_scored": n_scored,
            "hits": hits,
            "accuracy": (float(hits) / float(n_scored)) if n_scored > 0 else 0.0,
            "mean_nll": float(np.mean(nlls)) if nlls else 0.0,
            "vocab_size": self.vocab_size,
            "settle_info": settle_info,
        }

    def sleep_consolidate(self, *, replay_weight: float = 0.35) -> dict[str, Any]:
        """
        Quiet offline consolidation (`H1` / `H5` co-evolution):
        When `replay_weight > 0`, replays ONLY previously witnessed external episodes (strict
        `ReafferentCut`, zero new external tokens, zero hallucinated self-echoes) before running
        `sleep_settle_steps` of deeper shared-context geodesic settling. Passing `replay_weight=0.0`
        yields the exact equal-settling, zero-replay control arm.
        """
        w_rep = _check_float(replay_weight, "replay_weight", lo=0.0, hi=2.0)
        if len(self.foldcore_episodes) == 0 or self.vocab_size <= 1:
            return {"replayed_episodes": 0, "settle_steps": 0}

        n_replayed = 0
        if w_rep > 0.0:
            for ep in self.foldcore_episodes:
                for a_tok, b_tok in zip(ep[:-1], ep[1:]):
                    u = self.tok2idx[a_tok]
                    v = self.tok2idx[b_tok]
                    self._observe_transition(u, v, weight=w_rep)
            n_replayed = len(self.foldcore_episodes)

        settle_info = self.settle_shared_context(self.config.sleep_settle_steps)
        self.total_sleep_cycles += 1
        return {
            "replayed_episodes": n_replayed,
            "settle_steps": int(self.config.sleep_settle_steps),
            "max_tangent": settle_info["max_tangent"],
            "mean_k": settle_info["mean_k"],
        }

    def evaluate_unseen_sentences(self, sentences: Sequence[Sequence[str]]) -> dict[str, Any]:
        """
        Read-only prospective evaluation on held-out unseen sentences (`0`-bit state mutation!).
        """
        before = self.state_digest()
        hits = 0
        total = 0
        nlls: list[float] = []
        for sent in sentences:
            for prev_tok, next_tok in zip(sent[:-1], sent[1:]):
                if prev_tok in self.tok2idx and next_tok in self.tok2idx:
                    pred = self.predict_next_distribution(prev_tok, true_next_token=next_tok)
                    if pred.top_token == next_tok:
                        hits += 1
                    if pred.nll is not None:
                        nlls.append(pred.nll)
                    total += 1
        _require(self.state_digest() == before, "evaluate_unseen_sentences mutated manifold state")
        return {
            "n_scored": total,
            "hits": hits,
            "accuracy": (float(hits) / float(total)) if total > 0 else 0.0,
            "mean_nll": float(np.mean(nlls)) if nlls else 0.0,
            "perplexity": float(math.exp(float(np.mean(nlls)))) if nlls else 0.0,
        }

    def measure_role_geometry(
        self,
        role_by_token: Mapping[str, str],
        adjacent_cross_role_pairs: Sequence[tuple[str, str]],
    ) -> dict[str, float]:
        """
        Read-only diagnostic measuring emergent distributional geometry (strictly offline audit,
        never seen by the manifold during birth or settling!):
          - `mean_same_role_cos`: average cosine `<z_u, z_v>` across interchangeable same-role synonyms
          - `mean_adjacent_cross_role_cos`: average cosine across frequent 1-hop adjacent different-role pairs
          - `role_separation_gap = mean_same_role_cos - mean_adjacent_cross_role_cos`
            (> 0 means 2-hop distributional classes separated cleanly; <= 0 means 1-hop collapse!)
        """
        same_cos: list[float] = []
        present = [t for t in self.tokens if t in role_by_token]
        for i in range(len(present)):
            ti = present[i]
            zi = self.Z[self.tok2idx[ti]]
            for j in range(i + 1, len(present)):
                tj = present[j]
                if role_by_token[ti] == role_by_token[tj]:
                    zj = self.Z[self.tok2idx[tj]]
                    same_cos.append(float(np.dot(zi, zj)))

        adj_cos: list[float] = []
        for ta, tb in adjacent_cross_role_pairs:
            if ta in self.tok2idx and tb in self.tok2idx:
                adj_cos.append(float(np.dot(self.Z[self.tok2idx[ta]], self.Z[self.tok2idx[tb]])))

        m_same = float(np.mean(same_cos)) if same_cos else 0.0
        m_adj = float(np.mean(adj_cos)) if adj_cos else 0.0
        return {
            "mean_same_role_cos": m_same,
            "mean_adjacent_cross_role_cos": m_adj,
            "role_separation_gap": m_same - m_adj,
            "n_same_role_pairs": float(len(same_cos)),
            "n_adjacent_cross_pairs": float(len(adj_cos)),
        }
