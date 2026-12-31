# Experiment `R-J19` — The Living-Shortcut Self-Uncloaking Bridge (`living_shortcut_uncloaking_bridge`)

## Story Emerging from the Data

In Experiment `R-J18`, adding just a handful of rigid long-range shortcut wires across a large two-dimensional oscillator sheet erased the hidden boundary signal from an electrical-style measurement. That raised a natural question: what happens when the shortcut wires themselves obey the exact same living, self-adjusting bond law as the rest of the sheet instead of staying frozen?

The sealed run passed every pre-registered gate and check, and both independent re-scoring and a separately written simulator reproduced the same picture: **turning the shortcuts alive turns a fragile system into an actively self-pruning race.** Whenever a shortcut bridges two strongly disagreeing halves of the sheet, its bond weakens while simultaneously pulling the two halves back toward agreement. Below a size-independent density wall, the disagreeing shortcuts die first — leaving the boundary wide open and the sheet cleanly uncloaked while keeping every shortcut *inside* each region at full strength. Above that wall, the shortcuts win the race instead, pull both halves together, and fuse the sheet into one uniform phase. Because frozen shortcuts cannot die, a tiny handful is enough to hide (and at denser wiring, actively heal) the boundary, so living tolerance outstrips frozen tolerance by a factor that climbs sharply with sheet size.

Across completely scrambled, coordinate-free graphs initialized from a standard spectral split, the exact same living physics acted as a **sparsity-threshold amplifier**: it drove sparse two-group cuts down to machine-zero separation without harming within-group bonds, stayed silent on random partitions, random graphs, and weak phase contrasts, and honestly fused denser real communities past the same merger wall — confirming that living dynamics amplifies and filters cuts by cross-connectivity rather than discovering communities that spectral analysis had missed. Finally, switching to unified bond-led rates closed all three local-sheet questions carried over from `R-J18`: long interior slits tore to machine precision against the ideal discrete prediction, a three-regime noise map separated where conductance-based reading wins cleanly from where it weakens, and a forty-eight-world screening sample pinned down the frozen shortcut collapse with an explicit confidence interval.

---

## Technical Details & Receipts

- **Evidence Tiers:** `PROVEN (Lean 4)` (`10/10` kernel-checked declarations on `Foundation` `e62d4f1b58e6`, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only) + `MEASURED (Audited)` (**`PASS`: `4/4` strict gates, `37/37` empirical/numerical checks + `6/6` structural invariants**, `398` archived rows across `394` distinct primary seeds in `750_000..799_999`).
- **Formal Companion:** [LivingShortcutUncloakingBridge.lean](../living_shortcut_uncloaking_bridge_proof/LivingShortcutUncloakingBridge.lean) (SHA-256 `17e2d1cbcccb...`, [receipt.json](../living_shortcut_uncloaking_bridge_proof/receipt.json) `bdd02a588b2d...`).
- **Independent Cold-Start Audits (Opus 5.6):** [REVIEW.md](REVIEW.md) (R1 `0/7/8` → R2 `APPROVED FOR PIN` `0/0/6`) · [POST_RUN_REVIEW.md](POST_RUN_REVIEW.md) (`AUDIT PASSED WITH GUARDRAILS` `0/0/12`; `719` clean-room comparisons with `0` discrepancies; independent unsplit RK4 second simulator across `126/398` worlds reproducing `62.3 / 242.0 / 1,282.7` [`20.6×`] vs archived `62.9 / 249.4 / 1,292.4` [`20.56×`]).
- **Provenance & Bit-Exact Replay:**
  - `PIN` (`HEAD^` of archive): `4a3e43f4b1d10d6b8ce6dea7b6588a9ed87415c2` (`pre_run_bundle_sha256 = 7c93aab3eb1afd89bd06dc8277f77f4aca06a4fabb8fcc3b548ccf70b2a51aae`)
  - `ARCHIVE`: `32d3248d62b56b930df34c9a4a8538bac94223e6` (`4/4` files in `results/geometry_of_number/living_shortcut_uncloaking_bridge/`)
  - Bit-exact `4/4` replay verified under `-B -O` (`129.15s` author / `168.77s` auditor) and `-B` (`129.79s` author; Python `3.11.2`, NumPy `2.3.5`, SciPy `1.17.0`).
- **Interactive Visual Dashboard:** [comparison.html](../../../results/geometry_of_number/living_shortcut_uncloaking_bridge/comparison.html)
- **Operating Point:** `r_eff = 5.0`, exact `K* = 1.474270` (`1.4742699695`), unified rates `η_K = 1.0, η_θ = 0.5`, `A ≡ 0`, unpinned, `K(0) = K*`, `Δφ_0 = 2.5 rad` (Gate 2).

### Summary of Audited Gates

1. **Gate 1 (`8/8 PASS` — Numerical & Solver Foundations):**
   - Exact 14-stage Gauss continued fraction `R_U1` (`<= 7.77e-16`), PCG vs direct sparse LU on 2D+Weyl (`1.59e-15`).
   - Autonomous coupled `(θ, K)` RK2 monotone Free-Capital ascent on 2D+Weyl (`L = 16`) and scrambled (`N = 64`) graphs: `0` violations, `bal_qtr = 6.13e-8..2.42e-7`, `rk2_ratio = 0.0091..0.0677` (note `P2-12`: seed `750104` stayed tiny at `8.9e-8 → 1.4e-7` though not strictly second-order on the final halving).
   - First-order split-step Euler vs independent unsplit RK2 at `T = 40`: 2D+Weyl `K_err = 2.11e-5, G_err = 2.20e-9`; scrambled `K_err = 4.95e-7, l2_err = 9.83e-12`.
2. **Gate 2 (`12/12 PASS` — Living vs. Frozen Weyl-Shortcut Bridge & Causal Controls):**
   - **Empirical tolerance separation (`deg_living_05 / deg_frozen_05`):**
     - `L = 32` (`T = 160`): frozen `3.88` shortcuts (`deg = 0.00759`), living `0.477` (grid bracket `0.45–0.75`) → **`62.9×`** (`59–99×`)
     - `L = 64` (`T = 40`): frozen `6.66` shortcuts (`deg = 0.00325`), living `0.811` (bracket `0.75–1.05`) → **`249.4×`** (`231–323×`)
     - `L = 128` (`T = 40`): frozen `4.86` shortcuts (`deg = 0.000593`), living `0.767` (bracket `0.75–1.05`) → **`1,292.4×`** (`1,264–1,770×`), growth **`20.56×`** (bracket `12.8–29.8×`), consistent with `O(L²)`.
   - **Uncloaking & merger:** `6/6` uncloaked at `deg <= 0.45` across all `L` (`G_living/G_hom = 2.2e-11..3.4e-8`, `intra >= 0.9991`) and `6/6` at `deg = 0.75` for `L = 64, 128` (`5.1e-6, 1.97e-5`); `0/6` at `deg = 2.00` (opposite-world merger: `cross >= 0.989, wall >= 0.982, phase_sep <= 1.4e-7`). Subcritical sign tests `18/18` per `L` (`p_holm = 1.144e-5`, confirmatory formality since frozen shortcuts cannot prune).
   - **Causal double dissociation (`L = 64, deg = 0.40`):** `in_phase` stays intact (`wall = 1.000, cross = 1.000, G/Gh = 14.64`); pre-weakened `0.45 rad` decoy heals completely (`wall = 0.994, cross = 0.9996, G/Gh = 14.73`); `supercrit_living` (`2.5 rad`, full `K*`) self-uncloaks (`wall = 3.9e-11, cross = 2.3e-12, intra = 0.99993, G/Gh = 3.1e-9`).
   - **Timescale-ratio sweep (`L = 64`):** `η_K/η_θ = 1.5, 2.0, 3.0, 4.0` yields strictly rising crossings **`0.573 → 0.958 → 1.631 → 2.255`** (`3.93×`).
3. **Gate 3 (`8/8 PASS` — Scrambled Graph Spectral-Cut Amplification & Sparsity Filtering, `N = 256, 512`):**
   - `mod_low (d_out = 0.25)`: `12/12` cleaved at both `N = 256` (`λ_2: 0.592 → 8.8e-12, cross = 1.0e-11, intra = 1.000`) and `N = 512` (`λ_2: 0.619 → 6.1e-12, cross = 7.5e-12, intra = 1.000`), preserving `acc_frozen = 1.000 → acc_living = 1.000`.
   - All four controls (`96/96` worlds across both `N`): `0/12` cleaved on `mod_low_rand_init`, `er_null`, `mod_low_subcrit`, and `mod_wall` (`d_out = 1.50, acc_frozen = 0.997`, honest merger wall); `4/4` Fisher/Holm `p_holm = 1.479e-6`.
4. **Gate 4 (`9/9 PASS` — Local-Sheet Closures from `R-J18`):**
   - **4A (`L = 128` open-sheet slits):** Unified bond-led rates (`1.0/0.5, T = 80`) tear `ell = 16, 32, 64` to `k_slit = 6.78e-13`, matching the discrete ideal cut within `<= 5.4e-6` (`ell = 64`: `gain/ell = 0.735080` vs ideal `0.735082`, `gap = 2.22e-6`, beating paired `R-J18` `0.5/4.0, T = 65` `gap = 3.7–9.9%` on `4/4` worlds).
   - **4B (Three-regime noise phase map):** On `L = 128` full spanning seams: coarse readout (`4.5%`, `200` draws) `Schur AUROC = 1.000` vs `Rigid = 0.541` (`120.8×`); clipped additive per-bond (`25%`) `Schur SNR = 10.07 (AUROC 1.000)` vs `Rigid = 3.52 (0.995)` (`2.86×`, rising `1.64 → 2.28 → 2.86×` across `L = 32..128`); multiplicative per-bond (`25%`) `Schur SNR = 545.2` vs `Rigid = 4.35` (`125.4×`, rising `40.9 → 73.8 → 125.4×`). On `L = 128` `ell = 16` slits: additive `Schur AUROC = 0.979 (SNR 2.82)` vs `Rigid = 0.656 (0.50, 5.65×)`, while coarse noise weakens Schur (`AUROC 1.000 → 0.795 → 0.606`, `SNR 4.59 → 1.19 → 0.30`).
   - **4C (`n = 48` worlds):** Frozen 2D Weyl screening collapse gain **`30.51×`** (`rmse_u = 0.00801`), **`95%` bootstrap CI `[18.62×, 35.07×]`** (median `27.56×`); `α = 0.00110` drops `L = 128` drop to `3.46%`.

### Key Guardrails & Scope (`P2-1`–`P2-12`)

See [POST_RUN_REVIEW.md](POST_RUN_REVIEW.md) for the complete 12-item guardrail log. In particular:
- **Cloaking vs. healing (`P2-1`):** At `deg = 0.004` and the `1–16` frozen sweep, frozen shortcuts hide a torn wall; at `deg = 0.45`, they also re-synchronize the domains so the wall heals (`1.00 / 0.44 / 0.53 K*`, `phase_sep <= 0.04 rad`).
- **Scaling, degree, and transition band (`P2-2..P2-4`):** Tolerance growth (`20.56×`, bracket `12.8–29.8×`) is consistent with `O(L²)` with no measured power-law exponent; `deg` is total degree of structured Weyl `(3, 5)` shortcuts (~`37–42%` cross-wall); `deg = 0.75` (`L=32`) and `1.05` (`L=64, 128`) are transitional and integrator/horizon-sensitive (first-order split-Euler slightly favors pruning there); `L = 32` ran to `T = 160` vs `T = 40` at `L = 64, 128`.
- **Lean & Gate 3 scope (`P2-5`, `P2-6`):** Lean Theorems 4–5 are conservative sufficient conditions (`0.2521` and `5.464`) for a 2-domain mean-field ODE, not exact thresholds on the simulated sheets. Gate 3 is sparsity-threshold amplification of a supplied Fiedler cut (`acc_frozen = 1.000` already on `mod_low`; `mod_wall` genuine communities at `acc_frozen = 0.997` are fused), not community discovery or validation.
- **Gate 4 nuances (`P2-8..P2-11`):** Both rates and horizon changed vs `R-J18` in Gate 4A (all 4 baseline worlds also finish at `T = 160`, and stitching elimination rests on pre-run off-split evidence); coarse noise weakens Schur on small `ell = 16` slits; additive-noise SNR-ratio saturation was not observed up to `L = 128` (label saturation at larger `L` strictly as a prediction); Gate 4C scatter comes mainly from seam position on post-evolution frozen shortcuts.
- **Standing disclosures:** Gate 2 plants a `2.5 rad` two-domain contrast; Gate 3 initializes from the Fiedler split; Gate 4 uses a prescribed staggered gauge field with pinned edges; zero claims regarding integer factorization, expanders, or the Riemann Hypothesis.

See [PROTOCOL.md](PROTOCOL.md) and [REPLAY.md](REPLAY.md) for full reproduction commands.
