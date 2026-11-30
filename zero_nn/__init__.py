"""
zero_nn — Analytical Zero-Neural-Network Spectral-Nematic Representation Geometry.

Pure NumPy/SciPy implementation of:
  - Mean-centered Nematic Lohe (= Higham Nearest Correlation Matrix = 2nd-order InfoNCE)
  - Closed-form Fenichel Nyström spectral manifolds
  - Sub-millisecond zero-anchor-drift online insertion (Nyström & Frozen-Bath Lohe)
  - Strictly causal prefix nematic anti-collapse (0.0e+00 future leakage)
  - Rigid orthogonal Procrustes alignment, CSLS-ICP symmetry breaking & cluster Holm stats

Formal proofs verified in Lean 4 (`0 sorry`): project-89/Foundation
(PlatonicProcrustes.lean, CouplingLaplacianPlatonic.lean, ZeroNNFrontierTheorems.lean,
MolecularFieldGeometry.lean, DarbouxEnsembleGeometry.lean, SpectralLoheNystromDuality.lean,
CausalBurgShermanMorrison.lean).
"""

from .burg_resolvent import (
    FrozenBurgBath,
    adiabatic_burg_step,
    insert_online_burg_lohe,
    solve_burg_logdet_lohe,
    solve_directed_bipartite_product_sphere,
    solve_tikhonov_heat_kernel,
    solve_tikhonov_resolvent,
    water_filling_diagnostics,
)
from .causal_nematic import (
    causal_nematic_lohe_rollout,
    causal_prefix_nematic_force,
    causal_sherman_morrison_resolvent_force,
    causal_sherman_morrison_rollout,
)
from .coherence_capital import (
    CoherenceCapitalBath,
    CoherenceCapitalBurgBath,
    coherence_capital_log_gradient,
    coherence_capital_value,
    insert_online_coherence_capital,
    insert_online_coherence_capital_burg,
    solve_coherence_capital_burg,
    solve_coherence_capital_lohe,
)
from .living_manifold import (
    BatchIngestResult,
    IngestRecord,
    LivingPlatonicManifold,
    RatioMarginResult,
    SubsetSelectionResult,
    ratio_margin_score,
    scale_invariant_sep_ratio,
    select_max_surprise_subset,
)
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
from .procrustes_gauge import (
    SuperNodeFoldResult,
    TrigramGaugeOperatorBank,
    fit_abelian_torus_u1,
    fit_commuting_signed_orthogonal,
    fit_procrustes_orthogonal,
    fit_ridge_linear_operator,
    fit_trigram_gauge_operators,
    fold_sequence_with_r_super,
    max_orthogonality_error,
    max_pairwise_commutator,
    real_schur_torus_basis,
    relax_spherical_nematic_batch,
    relax_spherical_nematic_batch_diagnostics,
    transport_sentence_bidirectional_gauge,
)
from .sparse_coherence_capital import (
    SparseCoherenceCapitalBath,
    SparseDirectedCoherenceCapitalBath,
    build_sif_weights,
    embed_sentence_coherence_capital,
    insert_online_sparse_directed_coherence_capital,
    solve_sparse_coherence_capital,
    solve_sparse_directed_coherence_capital,
)

__version__ = "0.4.2"

__all__ = [
    "__version__",
    "row_l2_normalize",
    "build_sym_knn_coupling",
    "solve_nematic_lohe",
    "solve_boltzmann_lohe",
    "verify_infonce_nematic_identity",
    "participation_ratio",
    "wang_isola_uniformity",
    "water_filling_diagnostics",
    "FrozenBurgBath",
    "solve_burg_logdet_lohe",
    "insert_online_burg_lohe",
    "adiabatic_burg_step",
    "solve_tikhonov_resolvent",
    "solve_tikhonov_heat_kernel",
    "solve_directed_bipartite_product_sphere",
    "solve_nystrom",
    "NystromBath",
    "FrozenLoheBath",
    "insert_online_nystrom",
    "insert_online_frozen_bath",
    "causal_prefix_nematic_force",
    "causal_nematic_lohe_rollout",
    "causal_sherman_morrison_resolvent_force",
    "causal_sherman_morrison_rollout",
    "CoherenceCapitalBath",
    "CoherenceCapitalBurgBath",
    "coherence_capital_value",
    "coherence_capital_log_gradient",
    "solve_coherence_capital_lohe",
    "insert_online_coherence_capital",
    "solve_coherence_capital_burg",
    "insert_online_coherence_capital_burg",
    "SparseCoherenceCapitalBath",
    "SparseDirectedCoherenceCapitalBath",
    "solve_sparse_coherence_capital",
    "solve_sparse_directed_coherence_capital",
    "insert_online_sparse_directed_coherence_capital",
    "build_sif_weights",
    "embed_sentence_coherence_capital",
    "SuperNodeFoldResult",
    "TrigramGaugeOperatorBank",
    "fit_procrustes_orthogonal",
    "real_schur_torus_basis",
    "fit_abelian_torus_u1",
    "fit_commuting_signed_orthogonal",
    "fit_ridge_linear_operator",
    "max_orthogonality_error",
    "max_pairwise_commutator",
    "fit_trigram_gauge_operators",
    "transport_sentence_bidirectional_gauge",
    "relax_spherical_nematic_batch",
    "relax_spherical_nematic_batch_diagnostics",
    "fold_sequence_with_r_super",
    "LivingPlatonicManifold",
    "IngestRecord",
    "BatchIngestResult",
    "SubsetSelectionResult",
    "RatioMarginResult",
    "select_max_surprise_subset",
    "ratio_margin_score",
    "scale_invariant_sep_ratio",
    "ProcrustesChart",
    "fit_rigid_procrustes",
    "fit_csls_icp",
    "linear_cka",
    "pairwise_rsa_spearman",
    "grassmann_principal_cosines",
    "cluster_paired_test",
    "holm_adjust",
]
