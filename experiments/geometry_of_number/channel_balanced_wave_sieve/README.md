# Experiment `R-J9` — Channel-Balanced Wave-Crystal Scaling, Quadratic Lever-Arm Warp Capture, and Resonator-Anchored Two-Organ Medium Shift (`channel_balanced_wave_sieve`)

Tests the three targeted physical refinements diagnosed at the close of `R-J8` (`warp_gated_wave_sieve`):

1. **CLR-Synchronized Channel-Balanced Coherence Capital (`Refinement 1`):** Anonymous inverse-cardinality channel weights $w_o = (\bar{N} / N_o)^{0.85}$ ramp on *after* Stage-1 CLR lie-pruning begins and remain strictly time-independent across late Stage 1 and all of Stage 2 (`work_auto == 0.0`), preventing `5` dense operator channels from sacrificing sparse `×3` (`channel_balanced_capital_equalizes_sparse_channels_and_dominates_drop`, `channel_weighted_warp_gated_autonomous_ascent`).
2. **Quadratic Lever-Arm Warp-Capture & Cubic Tomlinson Scaling (`Refinement 2`):** Scales $\lambda_{\mathrm{cap}}(W) = 0.00045 (56 / W)^2$ and $g_{\mathrm{sw}}(W) = 0.020 (56 / W)^3$ (`g_flat = 64.0`) so cumulative parabolic phase bow $\frac{1}{8}|\epsilon|W^2$ at lasing ignition remains scale-invariant across $W = 56 \to 68$ (`quadratic_lever_arm_warp_scaling_invariance`).
3. **Wave-Train-Bracketed Resonator-Anchored Carrier Pull-In (`Refinement 3`):** Uses Organ 1's incoming wave-train (with `1/2, 1/3, 2/3, 3/4` subharmonic guards) solely to select the active medium's `±4%` pull-in bracket, then refines and locks $\hat{\omega}$ directly onto Organ 2's unordered physical resonator bank `tubes` (`bracketed_resonator_pull_in_isolates_shifted_medium_and_airy_detuning`).

## Package Structure
- [`PROTOCOL.md`](PROTOCOL.md) — Pre-registered 4-gate confirmatory protocol (`49` checks, `16` Holm–Bonferroni tests, sealed `>= 1600000` confirmatory namespace).
- [`REPLAY.md`](REPLAY.md) — Single-command verification and bit-exact `-B -O` replay instructions.
- [`worlds.py`](worlds.py) — Disjoint world generators (`DEV_SEEDS = 1200001..1200024` vs sealed `>= 1600000` including `W = 68` `+10000` seeds; zero oracle integer training pulses).
- [`physics.py`](physics.py) — Pure coupled-oscillator & wave physics (`dK/dt != 0`) for both organs + matched `R-J8` comparators (`rj8_unbalanced_warp_clr` and wave-train-only carrier lock).
- [`score.py`](score.py) — Exact paired sign tests, Holm–Bonferroni step-down adjustment, bootstrap CIs, and 49-check gate evaluator.
- [`run.py`](run.py) — `--smoke`, `--confirm`, `--verify-replay`, and `--print-bundle-sha` runner.
- [`test_channel_balanced_wave_sieve.py`](test_channel_balanced_wave_sieve.py) — `-B` / `-B -O` unit tests (including `W = 18` & `W = 60` 8-sector finite-difference gradients, AST label-isolation audit, and `+0.6%` tilt pull-in check).
- [`../channel_balanced_wave_sieve_proof/`](../channel_balanced_wave_sieve_proof/) — Verified Lean 4 proof companion (`19` declarations, `0 sorry`).
