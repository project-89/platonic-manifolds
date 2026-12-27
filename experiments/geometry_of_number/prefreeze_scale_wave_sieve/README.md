# Experiment `R-J10` — Pre-Freeze Fluid-Phase Channel Balancing, Courant/Rouse Multi-Scale Wave-Crystal Scaling, and Third-Rung Two-Organ Horizon Expansion (`prefreeze_scale_wave_sieve`)

- **Status:** Pre-registered candidate ready for cold pre-run review (`>= 1700000` confirmatory worlds sealed and unopened)
- **Formal Lean 4 Companion:** [`PrefreezeScaleWaveSieve.lean`](../prefreeze_scale_wave_sieve_proof/PrefreezeScaleWaveSieve.lean) (`PROVEN (Lean 4)` — `22` verified declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only on `Foundation` `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`)
- **Pre-Registration Protocol:** [`PROTOCOL.md`](PROTOCOL.md) (`4` gates, `53` literal primary checks, `17` primary Holm–Bonferroni paired sign tests)
- **Replay Guide:** [`REPLAY.md`](REPLAY.md)

## Overview

`R-J10` directly tests the three zero-free-knob physical mechanisms diagnosed from `R-J9` (`channel_balanced_wave_sieve`):

1. **Pre-Freeze Fluid-Phase Channel Balancing & Matched Settling Horizon (`Closing R-J9 Gates 2 & 3`):** Engages `CliffordCLR` lie-pruning (`0.58 * t_cool1`) and completes inverse-cardinality channel balancing (`0.74 -> 0.96 * t_cool1 < t_cool1`) while Cauchy–Lorentz spatial forces are still in their warm fluid phase ($\sigma \sim \Delta$, peak restoring force $1/\Delta$) rather than frozen behind cold glass barriers ($\sigma_c \ll \Delta$, force $< 4(\sigma_c/\Delta)^2 / \Delta$), paired with unified Stage-2 horizon $T_2(W) = 45.0\,(W/56)^2$.
2. **Courant Optical-Stability & Rouse Acoustic-Unfolding Multi-Scale Invariance (`W = 56, 68, 84`):** Scales vertex, operator, and origin mobilities as $(56/W)^2$, hot capture width as $\sigma_{\mathrm{hot},0}(56/W)$, and all cooling/settling durations as $(W/56)^2$, keeping explicit RK2 optical Courant number $< 2$ and dimensionless Rouse chain-unfolding phase invariant across crystal sizes without ad-hoc graph forces.
3. **Third-Rung Zero-Oracle Two-Organ Horizon Expansion (`(W = 68 vs 84) × (D_max = 67 vs 83)`) & High-Span Medium Shift (`W = 68 → D_max = 53`):** Expands Organ 1 to `W = 84` and Organ 2 to `420` unordered physical tubes (`D_max = 83`) to rescue `R-J9`'s blind `[5041..6889]` (`71 ≤ spf, P^+ ≤ 83`) composite band while shifting the new blind horizon to `[7921..11999]` (`spf >= 89`), alongside `1.37×` resonator-anchored medium shift on `364` unordered tubes (`W = 68 → D_max = 53`).
