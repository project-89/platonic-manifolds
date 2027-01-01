"""Experiment NA-1: Blind Non-Abelian Symmetry Discovery & Zero-Shot Composition
on a Living Gauge-Coupled Oscillator Lattice (dK/dt != 0).

Pure physics, mathematics, and geometry (zero neural networks, zero backpropagation,
zero trained weights). All dynamics descend from the Free Coherence Capital
functional with exact CliffordCLR bond adaptation.
"""

from .physics import (
    LatticeConfig,
    bessel_r0,
    clr_cost_exact,
    clr_cost_slope,
    clr_drift,
    clr_equilibrium,
    edge_alignments,
    exact_ascent_rate,
    free_gauge_capital,
    gen_corr_matrices,
    grad_R,
    grad_V,
    predict_words,
    rotor_omega,
    solve_direct_lookup,
    solve_gauge_lattice,
    solve_static_spectral_procrustes,
    step_continuous_ascent,
)
from .worlds import (
    DEV_SEED_LO,
    DEV_SEED_HI,
    SEALED_SEED_LO,
    SEALED_SEED_HI,
    WorldInstance,
    build_suite_worlds,
    get_suite_seed_schedule,
)

__all__ = [
    "DEV_SEED_LO",
    "DEV_SEED_HI",
    "SEALED_SEED_LO",
    "SEALED_SEED_HI",
    "LatticeConfig",
    "WorldInstance",
    "bessel_r0",
    "build_suite_worlds",
    "get_suite_seed_schedule",
    "clr_cost_exact",
    "clr_cost_slope",
    "clr_drift",
    "clr_equilibrium",
    "edge_alignments",
    "exact_ascent_rate",
    "free_gauge_capital",
    "gen_corr_matrices",
    "grad_R",
    "grad_V",
    "predict_words",
    "rotor_omega",
    "solve_direct_lookup",
    "solve_gauge_lattice",
    "solve_static_spectral_procrustes",
    "step_continuous_ascent",
]
