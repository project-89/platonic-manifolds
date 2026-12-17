"""
Dual-mode (`python3` & `python3 -O`) unit tests for `zero_nn.blank_slate_manifold` (`H5`).
Verifies:
  1. AST runtime purity (zero bare `assert`, zero `scipy`/ML/pickle).
  2. Strict empty birth at tick 0 (`vocab_size == 0`, zero pre-settled corpus anchors).
  3. Exact `O(D)` proper-rotation & full Haar improper-reflection (`det(Q) = -1`) covariance
     (`<= 1e-12`) across geodesic settling, FoldCore sleep consolidation, and prospective prediction.
  4. `0`-bit state mutation during `predict_next_distribution` and `evaluate_unseen_sentences`.
  5. Strict 2-hop shared-context resonance role separation (`gap > 0.35`, beating `one_hop_adjacency`
     collapse `gap < 0`, `freeze_manifold=True`, and `freeze_bonds=True`!).
  6. FoldCore quiet sleep consolidation improves role separation & unseen-sentence NLL without any
     new external tokens (strict `ReafferentCut`).
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from zero_nn.blank_slate_manifold import BlankSlateCoEvolvingManifold, BlankSlateManifoldConfig

_MODULE_PATH = Path(__file__).resolve().parent.parent / "zero_nn" / "blank_slate_manifold.py"

_ROLE_GROUPS = {
    "DET": ["id_01", "id_02"],
    "SUBJ": ["id_11", "id_12", "id_13", "id_14"],
    "VERB": ["id_21", "id_22", "id_23", "id_24"],
    "OBJ": ["id_31", "id_32", "id_33", "id_34"],
    "END": ["id_41"],
}
_ROLE_BY_TOK = {tok: r for r, toks in _ROLE_GROUPS.items() for tok in toks}

_TRAIN_EPS = [
    ("id_01", "id_11", "id_21", "id_31", "id_41"),
    ("id_02", "id_11", "id_22", "id_32", "id_41"),
    ("id_01", "id_12", "id_21", "id_31", "id_41"),
    ("id_02", "id_12", "id_23", "id_33", "id_41"),
    ("id_01", "id_13", "id_21", "id_32", "id_41"),
    ("id_02", "id_13", "id_24", "id_34", "id_41"),
    ("id_01", "id_14", "id_22", "id_33", "id_41"),
    ("id_02", "id_14", "id_24", "id_31", "id_41"),
    ("id_01", "id_11", "id_22", "id_34", "id_41"),
    ("id_02", "id_12", "id_23", "id_32", "id_41"),
    ("id_01", "id_13", "id_24", "id_33", "id_41"),
    ("id_02", "id_14", "id_21", "id_34", "id_41"),
]

_UNSEEN_TEST = [
    ("id_11", "id_23", "id_31"),
    ("id_11", "id_24", "id_32"),
    ("id_12", "id_22", "id_31"),
    ("id_12", "id_24", "id_32"),
    ("id_13", "id_22", "id_31"),
    ("id_13", "id_23", "id_34"),
    ("id_14", "id_23", "id_31"),
    ("id_14", "id_23", "id_34"),
]


def _make_haar_orth(dim: int, seed: int, *, det_sign: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    diag_s = np.sign(np.diag(r))
    diag_s[diag_s == 0.0] = 1.0
    q = q * diag_s[None, :]
    if (np.linalg.det(q) > 0.0) != (det_sign > 0):
        q[:, 0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float64)


def test_ast_runtime_purity() -> None:
    src = _MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert not asserts, f"Found bare assert statements at lines {[a.lineno for a in asserts]}"
    forbidden = {"scipy", "torch", "sklearn", "tensorflow", "jax", "keras", "pickle"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden


def test_empty_at_tick_zero_and_zero_mutation_eval() -> None:
    m = BlankSlateCoEvolvingManifold(config=BlankSlateManifoldConfig(dim=10), seed=7)
    assert m.vocab_size == 0
    assert m.Z.shape == (0, 10)
    assert m.K.shape == (0, 0)
    assert m.A.shape == (0, 0)
    assert m.total_tokens_seen == 0
    pred_empty = m.predict_next_distribution("id_11")
    assert pred_empty.top_token is None and pred_empty.probs_by_token == {}

    for ep in _TRAIN_EPS:
        m.observe_episode(ep)
    assert m.vocab_size == len(_ROLE_BY_TOK)

    d_before = m.state_digest()
    _ = m.predict_next_distribution("id_11", true_next_token="id_23")
    ev = m.evaluate_unseen_sentences(_UNSEEN_TEST)
    assert ev["n_scored"] == 16
    assert m.state_digest() == d_before


@pytest.mark.parametrize("det_sign", [1, -1])
def test_exact_orthogonal_and_reflection_covariance_before_between_and_after_births(det_sign: int) -> None:
    """Pathwise O(D) + det=-1 covariance MUST hold BEFORE, BETWEEN, and AFTER new token births!"""
    d = 12
    Q = _make_haar_orth(d, 707 + det_sign, det_sign=det_sign)
    assert (np.linalg.det(Q) > 0.0) == (det_sign > 0)

    cfg = BlankSlateManifoldConfig(dim=d, settle_steps_per_episode=1, sleep_settle_steps=12)

    # Case 1: Transform applied BEFORE any token is born (tick 0!)
    m_pre1 = BlankSlateCoEvolvingManifold(config=cfg, seed=19)
    m_pre2 = BlankSlateCoEvolvingManifold(config=cfg, seed=19)
    m_pre2.apply_orthogonal_frame(Q)
    for ep in _TRAIN_EPS:
        m_pre1.observe_episode(ep)
        m_pre2.observe_episode(ep)
    m_pre1.sleep_consolidate()
    m_pre2.sleep_consolidate()
    assert float(np.max(np.abs(m_pre1.Z @ Q.T - m_pre2.Z))) < 1e-12
    pp1 = m_pre1.predict_next_distribution("id_11", true_next_token="id_23")
    pp2 = m_pre2.predict_next_distribution("id_11", true_next_token="id_23")
    assert max(abs(pp1.probs_by_token[k] - pp2.probs_by_token[k]) for k in pp1.probs_by_token) < 1e-12

    # Case 2: Transform applied BETWEEN episode 1 and remaining episodes (mid-stream new token births!)
    m_mid1 = BlankSlateCoEvolvingManifold(config=cfg, seed=29)
    m_mid2 = BlankSlateCoEvolvingManifold(config=cfg, seed=29)
    m_mid1.observe_episode(_TRAIN_EPS[0])
    m_mid2.observe_episode(_TRAIN_EPS[0])
    assert m_mid1.vocab_size < len(_ROLE_BY_TOK)  # Confirm more new tokens will be born AFTER reflection!
    m_mid2.apply_orthogonal_frame(Q)
    for ep in _TRAIN_EPS[1:]:
        m_mid1.observe_episode(ep)
        m_mid2.observe_episode(ep)
    m_mid1.sleep_consolidate()
    m_mid2.sleep_consolidate()

    assert float(np.max(np.abs(m_mid1.Z @ Q.T - m_mid2.Z))) < 1e-12
    assert float(np.max(np.abs(m_mid1.K - m_mid2.K))) < 1e-12
    assert float(np.max(np.abs(m_mid1.A - m_mid2.A))) < 1e-12
    assert float(np.max(np.abs(Q @ m_mid1.U_global @ Q.T - m_mid2.U_global))) < 1e-12

    p1 = m_mid1.predict_next_distribution("id_11", true_next_token="id_23")
    p2 = m_mid2.predict_next_distribution("id_11", true_next_token="id_23")
    max_p_err = max(abs(p1.probs_by_token[k] - p2.probs_by_token[k]) for k in p1.probs_by_token)
    assert max_p_err < 1e-12
    assert p1.top_token == p2.top_token


def test_two_hop_resonance_beats_one_hop_frozen_and_benefits_from_sleep() -> None:
    adj_pairs = list({(a, b) for ep in _TRAIN_EPS for a, b in zip(ep[:-1], ep[1:])})

    def run_variant(mode: str, *, f_man: bool = False, f_bnd: bool = False, do_sleep: bool = True):
        cfg = BlankSlateManifoldConfig(
            dim=12,
            context_mode=mode,
            freeze_manifold=f_man,
            freeze_bonds=f_bnd,
            settle_steps_per_episode=1,
            sleep_settle_steps=18,
        )
        m = BlankSlateCoEvolvingManifold(config=cfg, seed=23)
        for _ in range(2):
            for ep in _TRAIN_EPS:
                m.observe_episode(ep)
        if do_sleep:
            m.sleep_consolidate()
        g = m.measure_role_geometry(_ROLE_BY_TOK, adj_pairs)
        ev = m.evaluate_unseen_sentences(_UNSEEN_TEST)
        return m, g["role_separation_gap"], ev["mean_nll"]

    m_live, gap_live, nll_live = run_variant("two_hop_resonance", do_sleep=True)
    _, gap_nosleep, nll_nosleep = run_variant("two_hop_resonance", do_sleep=False)
    _, gap_1hop, nll_1hop = run_variant("one_hop_adjacency", do_sleep=True)
    _, gap_fman, nll_fman = run_variant("two_hop_resonance", f_man=True, do_sleep=True)
    m_fbnd, gap_fbnd, nll_fbnd = run_variant("two_hop_resonance", f_bnd=True, do_sleep=True)

    # Living two-hop resonance builds strong positive role separation and low unseen NLL
    assert gap_live > 0.40
    assert gap_1hop < 0.0
    assert gap_live > gap_1hop + 0.50
    assert gap_live > gap_fman + 0.40
    assert gap_live > gap_fbnd + 0.40
    assert nll_live < nll_1hop - 1.0
    assert nll_live < nll_fman - 1.0
    assert nll_live < nll_fbnd - 1.0

    # Frozen bonds genuinely keeps K == 0 and A == 0!
    assert float(np.max(np.abs(m_fbnd.K))) == 0.0
    assert float(np.max(np.abs(m_fbnd.A))) == 0.0
    assert float(np.max(np.abs(m_live.K))) > 0.1
    assert float(np.max(np.abs(m_live.A))) > 0.1

    # Sleep consolidation improves both role geometry and unseen NLL with zero new external tokens
    assert gap_live > gap_nosleep
    assert nll_live < nll_nosleep
