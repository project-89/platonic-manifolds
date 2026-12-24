"""CPU unit tests for M3D-27 (joint3d01) Commit-1a molecule-blind prompts, geometry, and deterministic tare selection."""
from __future__ import annotations

import math
import numpy as np

from experiments.molecular_3d_reconstructed.joint3d_engine import (
    Y3_UNIT,
    build_merged_2d_screen_grid,
    pca_plane_3_equilateral,
    principal_angles_deg,
    select_2d_tare_candidates,
    symmetric_lowdin_np,
)
from experiments.molecular_3d_reconstructed.joint3d_prompts import (
    JOINT_ALL_6_ORDERS,
    JOINT_COMBOS_8,
    JOINT_PARAPHRASE_FAMILIES,
    build_joint_candidate,
    parse_2d_label,
    parse_joint3d_fg,
    verify_joint3d_prompts,
)


def test_prompts_zero_leaks_and_uniqueness() -> None:
    res = verify_joint3d_prompts()
    assert res["verified"] is True
    assert res["n_families"] == 2
    assert res["n_orders"] == 6
    for fam in JOINT_PARAPHRASE_FAMILIES:
        for order in JOINT_ALL_6_ORDERS:
            cands = [build_joint_candidate(fam, order, p, c, s) for p, c, s in JOINT_COMBOS_8]
            assert len(set(cands)) == 8


def test_affine_barycentric_exact_interpolation_on_skewed_triangle() -> None:
    rng = np.random.default_rng(2026)
    # Construct a heavily skewed non-equilateral triangle in R^64 (meta shrunk 5x toward centroid!)
    raw = rng.standard_normal((3, 64))
    raw[1] = 0.8 * raw[2] + 0.2 * raw[0] + 0.05 * rng.standard_normal(64)
    info = pca_plane_3_equilateral(raw)
    assert info["valid"] is True
    assert info["interp_err"] < 1e-13
    # Verify F_aff Y^T == H_c^T identically whereas F_eq does NOT interpolate a skewed triangle
    hc = info["hc"]
    F_aff = info["F_aff"]
    F_eq = info["F_eq"]
    err_aff = float(np.max(np.abs((F_aff @ Y3_UNIT.T) - hc.T)))
    err_eq = float(np.max(np.abs((F_eq @ Y3_UNIT.T) - hc.T)))
    assert err_aff < 1e-13
    assert err_eq > 0.1


def test_lowdin_permutation_equivariance_and_distortion_bound() -> None:
    rng = np.random.default_rng(77)
    U, _ = np.linalg.qr(rng.standard_normal((128, 3)))
    # Inject small controlled cross-talk so ||G - I||_2 = rho < 1
    V = U + 0.12 * rng.standard_normal((128, 3))
    Vn = V / np.linalg.norm(V, axis=0, keepdims=True)
    G = Vn.T @ Vn
    rho = float(np.linalg.norm(G - np.eye(3), ord=2))
    assert 0.0 < rho < 0.8

    Q, min_eig, n_floor = symmetric_lowdin_np(Vn)
    assert n_floor == 0
    assert min_eig > 0.2
    assert float(np.max(np.abs(Q.T @ Q - np.eye(3)))) < 1e-12

    # Quantitative Lean Theorem 2 bound: ||Q - Vn||_2 <= rho / (1 + sqrt(1 - rho))
    bound = rho / (1.0 + math.sqrt(1.0 - rho))
    actual = float(np.linalg.norm(Q - Vn, ord=2))
    assert actual <= bound + 1e-12

    # Exact column-permutation equivariance: Q(V Pi) == Q(V) Pi
    perm = [2, 0, 1]
    Qp, _, _ = symmetric_lowdin_np(Vn[:, perm])
    assert float(np.max(np.abs(Qp - Q[:, perm]))) < 1e-12


def test_parsers_strict_and_negation_safe() -> None:
    assert parse_2d_label(" ortho position.") == "ortho"
    assert parse_2d_label(" meta position.") == "meta"
    assert parse_2d_label(" para position.") == "para"
    assert parse_2d_label(" not ortho.") == "none"
    assert parse_2d_label(" ortho or meta position.") == "conflict"

    assert parse_joint3d_fg(" nonpolar; Ring: carbocyclic; Stereo: cis.") == ((0, 0, 0), "ok")
    assert parse_joint3d_fg(" polar; Ring: heterocyclic; Stereo: trans.") == ((1, 1, 1), "ok")
    assert parse_joint3d_fg(" non-polar; Ring: heterocyclic; Stereo: cis.") == ((0, 1, 0), "ok")
    assert parse_joint3d_fg(" polar; Ring: carbocyclic; Stereo: cis or trans.")[0] is None
    assert parse_joint3d_fg(" not polar; Ring: carbocyclic; Stereo: cis.")[0] is None
    assert parse_joint3d_fg(" polar; Ring: aromatic; Stereo: cis.")[0] is None


def test_merged_2d_grid_and_deterministic_selector() -> None:
    uniq, idx2, idx15 = build_merged_2d_screen_grid()
    assert len(idx2) == 289 and len(idx15) == 289
    assert len(uniq) < 289 + 289  # shared points like (0,0) deduplicated
    # Verify exact historical coordinate (0.5625, -0.1875) is present in uniq
    dists = np.linalg.norm(uniq - np.array([[0.5625, -0.1875]]), axis=1)
    assert float(np.min(dists)) < 1e-12

    # Assign labels by nearest shifted Voronoi center around t_true = (0.5, -0.25)
    t_true = np.array([0.5, -0.25])
    shifted = uniq - t_true[None, :]
    cls_idx = np.argmax(shifted @ Y3_UNIT.T, axis=1)
    names = ("ortho", "meta", "para")
    lbls = [names[int(i)] for i in cls_idx]
    has3, cands = select_2d_tare_candidates(uniq, lbls, top_k=8)
    assert has3 is True
    assert len(cands) == 8
    # Best candidate should be right near t_true
    assert float(np.linalg.norm(cands[0] - t_true)) < 0.25


def test_principal_angles_sanity() -> None:
    A = np.eye(10, 3)
    B = np.eye(10, 6)[:, 3:]
    angs = principal_angles_deg(A, B)
    assert all(abs(a - 90.0) < 1e-9 for a in angs)
