"""
zero_nn — Analytical Zero-Neural-Network Spectral-Nematic Representation Geometry.

Pure NumPy/SciPy implementation of:
  - Mean-centered Nematic Lohe (= Higham Nearest Correlation Matrix = 2nd-order InfoNCE)
  - Closed-form Fenichel Nyström spectral manifolds
  - Sub-millisecond zero-anchor-drift online insertion (Nyström & Frozen-Bath Lohe)
  - Strictly causal prefix nematic anti-collapse (0.0e+00 future leakage)
  - Rigid orthogonal Procrustes alignment, CSLS-ICP symmetry breaking & cluster Holm stats

Formal proofs verified in Lean 4 (`0 sorry`): project-89/Foundation
(PlatonicProcrustes.lean, CouplingLaplacianPlatonic.lean, ZeroNNFrontierTheorems.lean).
"""

from .causal_nematic import causal_nematic_lohe_rollout, causal_prefix_nematic_force
from .nematic_lohe import (
    build_sym_knn_coupling,
    participation_ratio,
    row_l2_normalize,
    solve_boltzmann_lohe,
    solve_nematic_lohe,
    verify_infonce_nematic_identity,
    wang_isola_uniformity,
)
from .nystrom import (
    FrozenLoheBath,
    NystromBath,
    insert_online_frozen_bath,
    insert_online_nystrom,
    solve_nystrom,
)
from .procrustes import (
    ProcrustesChart,
    cluster_paired_test,
    fit_csls_icp,
    fit_rigid_procrustes,
    grassmann_principal_cosines,
    holm_adjust,
    linear_cka,
    pairwise_rsa_spearman,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "row_l2_normalize",
    "build_sym_knn_coupling",
    "solve_nematic_lohe",
    "solve_boltzmann_lohe",
    "verify_infonce_nematic_identity",
    "participation_ratio",
    "wang_isola_uniformity",
    "solve_nystrom",
    "NystromBath",
    "FrozenLoheBath",
    "insert_online_nystrom",
    "insert_online_frozen_bath",
    "causal_prefix_nematic_force",
    "causal_nematic_lohe_rollout",
    "ProcrustesChart",
    "fit_rigid_procrustes",
    "fit_csls_icp",
    "linear_cka",
    "pairwise_rsa_spearman",
    "grassmann_principal_cosines",
    "cluster_paired_test",
    "holm_adjust",
]
