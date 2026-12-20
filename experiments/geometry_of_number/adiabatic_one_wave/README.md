# Experiment R-X17 — The Adiabatic One-Wave Bridge (Intrinsic Gauge-Wave Adelic Coupling)

## Story Emerging from the Data

**What we were testing.** In our previous experiment, we placed two completely separate maps of the same finite set of numbers side by side: an open number line learning addition and prime scaling, and a wrapping modular clock learning jumps around a dial. Neither map shared a single arithmetic link with the other, even after false clues were planted. We asked whether one single living wave — carrying self-adjusting springs that strengthen on real alignment and wither on noise — could tie those two geometries together so well that it translates completely unseen numbers back and forth across the bridge and sharpens the number line's estimate of each prime's size. Our previous run showed vivid sparks on the smaller clock, yet failed every formal gate overall because the larger clock hit a numerical wall, the wave's springs starved themselves before its viewing window finished opening, and the window opened too abruptly for the higher harmonics to lock. In this experiment we fixed all three mechanical defects with one single universal law and tested whether the bridge would now hold from the smaller clock through heavy corruption all the way up to the larger twelve-dimensional clock.

**Did it pass?** **Yes — cleanly and completely.** Every pre-registered gate and every individual check passed across the full production suite, the entire run reproduced bit-for-bit on strict replay, the accompanying formal proofs checked without gaps, and a fresh independent cross-model audit signed off with zero blocking issues while laying out clear guardrails on what the secondary diagnostics show.

**Mechanically, why it behaved this way.** Slowing the open number line's step size in step with the number of sites removed the numerical instability on the larger clock outright. Waiting to let the wave's self-adjusting springs adapt until its reach window had finished widening smoothly alongside a gentle turn-on prevented the springs from starving long-range pairs before they had a chance to meet. Once given that calm runway, the wave locked cleanly onto the true correspondence across the training sites, amplified its own springs, and carried the shared geometry straight onto the held-out sites it had never seen — while with a scrambled correspondence it failed to align and starved its own springs away, protecting the number line from the damage a frozen-spring decoy inflicts. Just as importantly, the full diagnostic record reveals a clean geometric split: coupling the wave reliably sharpened the number line's multiplicative prime scales, yet did **not** reliably straighten global ruler placement across every noisy world — in a couple of worlds the wave folded an otherwise intact line, while in a few others it untangled a folded one.

**What this tells us to try next.** Two sharp follow-ups stand out immediately: first, take the settled uncoupled maps and fit a wave to them after the fact to separate how much of the unseen translation requires growing the wave alongside the maps versus simply reading off an already-existing correspondence; second, investigate why the wave occasionally folds a healthy line on heavily corrupted worlds and tighten future "no-worse" checks from sample-mean margins to full inferential confidence intervals.

---

## Technical Details & Receipts

**Epistemic Tier:** `PROVEN (Lean 4)` (`10` declarations, `0 sorry`) + `MEASURED (Audited)` (`overall_pass = True`, **`4/4` gates**, **`52/52` primary checks**, `78` production worlds `1000001..1000078`).

### Provenance, Replay & Cross-Model Audits
- **Pre-Registered Protocol & Replay Guide:** [PROTOCOL.md](PROTOCOL.md) · [REPLAY.md](REPLAY.md)
- **Lean 4 Formal Proof Packet (`PROVEN (Lean 4)`):** [AdiabaticOneWave.lean](../adiabatic_one_wave_proof/AdiabaticOneWave.lean) · [Proof README](../adiabatic_one_wave_proof/README.md) · [Proof Receipt](../adiabatic_one_wave_proof/receipt.json) (`10` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, pinned to Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`, verified under both `-B` and `-B -O`).
- **Pre-Run Review Ledger (Codex `gpt-6.3-astra`, R1 `HOLD` -> R2 `APPROVED FOR PIN`, `0 P0 / 0 P1 / 2 P2`):** [REVIEW.md](REVIEW.md)
- **Post-Run Cold Independent Audit (Claude Opus 5.5, `AUDIT PASS WITH GUARDRAILS`, `0 P0 / 0 P1 / 12 P2`):** [POST_RUN_REVIEW.md](POST_RUN_REVIEW.md)
- **Locked Git `PIN`:** `c39b95513d1cb44ef1eb0de092b552ab6ebe5d72` (`14`-file `pre_run_bundle_sha256 = 3fd31f9a88e1f8ff9ba4d4b53fbb0bd083b87e7bbc3438f77b45ab2378f4f024`)
- **Immutable Raw `ARCHIVE`:** `6392d532050ca740d73b3066a081516da1061ec2` (`ARCHIVE^ == PIN`, exact `7` files in `results/geometry_of_number/adiabatic_one_wave/`, `0`-byte diff on all `14` `BUNDLE_FILES`)
- **Production Runtime:** `1818.6s` (`8` workers, single-threaded BLAS pinned, Python `3.11.2`, NumPy `2.3.5`, SciPy `1.17.0`, macOS ARM64)
- **Full `-B -O` Bit-Exact Replay:** **`PASS` (`100%` BIT-EXACT across all `6` deterministic artifacts in `3507.9s`)**; independent Claude Opus 5.5 `-B -O` spot replay verified `5/5` worlds across all `4` gates (`0` scalar mismatches) and **`51/51` `.npy` members in `raw_arrays.npz` byte-identical**, plus clean-room recomputation of all `52/52` checks (`0` mismatches).
- **SHA-256 Receipts (`results/geometry_of_number/adiabatic_one_wave/receipts.sha256`):**
  - `raw_results.json`: `16a922f22abbdacbb038cbc032d8a6e99cdde216e375d570a0c81488d6b6f59b`
  - `verdict.json`: `6b22512811ac07ab5cf031d633a483598574f6fd023ab20d880cac3ce2b13b5f`
  - `summary.json`: `7850c09dc6ce177a6fada0fb7ef79cc8dd960e8a6abbdd5fb00965f01de3345f`
  - `raw_arrays.npz`: `338eb45a2809407ce4c8c707e5d38c00fbe3216b1c256d6d245ee9ec87a441e6`
  - `manifest.json`: `5596ec01f682b75b7fe377ab0117428cc106ef264c3953978272d7bd6445e31a`

---

### Four-Gate Confirmatory Scoreboard (`4/4` Gates, `52/52` Checks PASS)

#### Gate 1 — First Laws, Exact Fréchet, 4-Symmetry Invariance & Full-Window Autonomous Lyapunov (`n = 6`, `22/22 PASS`)
- `frechet_max_err = 4.03e-9` (`<= 1e-8`), `gauge_max_err = 3.43e-15` (`<= 1e-12`).
- **`Z_30` (`1000001..1000003`):** `work_auto = 0.0`, `max_balance_err = 4.37e-8`, `min_dF_post = +3.65e-5`, `max_refine_ratio = 0.249979`, `min_pred_agree = 1.000` (across `ar_held`, `fi_held`, `x2q_held`, `q2x_held`), `restore_diff = 0.0 / 0.0`, `min_K = 1.23e-39 > 0`.
- **`Z_42` (`1000004..1000006`):** `work_auto = 0.0`, `max_balance_err = 4.33e-7`, `min_dF_post = +4.15e-5`, `max_refine_ratio = 0.249941`, `min_pred_agree = 1.000`, `restore_diff = 0.0 / 0.0`, `min_K = 1.96e-39 > 0`.

#### Gates 2–4 — Primary Holm-4 Contrasts & Arm Summaries (`n = 24` worlds per gate; `30/30 PASS`)

| Metric / Primary Contrast | Gate 2: `Z_30` (`25%` nom. lies, `6` held) | Gate 3: `Z_30` (`35%` open / `25%` clock nom. lies, `6` held) | Gate 4: `Z_42` `SO(12)` (`25%` nom. lies, `8` held) |
|---|---|---|---|
| `c_wave` (`one_wave` vs `shuffled`) | **`0.962` vs `0.214`** (`24/0/0`, `p_holm = 2.38e-7`) | **`0.859` vs `0.186`** (`24/0/0`, `p_holm = 2.38e-7`) | **`0.811` vs `0.063`** (`24/0/0`, `p_holm = 2.38e-7`) |
| `K_wave` (`one_wave` vs `shuffled`) | **`1.266` vs `0.034`** (`24/0/0`, `p_holm = 2.38e-7`) | **`0.982` vs `0.034`** (`24/0/0`, `p_holm = 2.38e-7`) | **`0.879` vs `0.008`** (`24/0/0`, `p_holm = 2.38e-7`) |
| `held_trans` (`one_wave` vs `shuffled`) | **`92.7%` vs `2.4%`** (`24/0/0`, `p_holm = 2.38e-7`) | **`80.2%` vs `2.4%`** (`23/0/1`, `p_holm = 2.38e-7`) | **`82.6%` vs `2.9%`** (`23/1/0`, `p_holm = 2.98e-6`) |
| `x2q_held` / `q2x_held` (diag.) | `90.3%` / `95.1%` (`>= 75%` in `22/24` worlds) | `75.0%` / `85.4%` (`>= 75%` in `17/24` worlds) | `80.2%` / `84.9%` (`>= 75%` in `19/24` worlds) |
| `lam_err` (`one_wave` vs `decoupled`, med. diff & CI) | **`0.0151` (med `0.0060`) vs `0.0314` (med `0.0223`)** (`23/1/0`, `med_Δ = +0.0173`, CI `[0.0087, 0.0199]`, `p_holm = 1.49e-6`) | **`0.0967` (med `0.0126`) vs `0.1055` (med `0.0335`)** (`18/6/0`, `med_Δ = +0.0165`, CI `[0.0086, 0.0224]`, `p_holm = 0.0113`) | **`0.0714` (med `0.0238`) vs `0.1031` (med `0.0771`)** (`20/4/0`, `med_Δ = +0.0395`, CI `[0.0235, 0.0539]`, `p_holm = 7.72e-4`) |
| `arch_held` (`one_wave` vs `decoupled`, descriptive margin) | `95.1%` vs `95.1%` (`24/24` ties, Δ `0.000`) | `88.2%` vs `90.0%` (Δ `-0.017`, CI `[-0.0466, +0.0098]`) | `91.8%` vs `93.5%` (Δ `-0.017`, CI `[-0.0500, +0.0067]`) |
| `fin_held` (`one_wave` vs `decoupled`, descriptive margin) | `95.4%` vs `95.8%` (Δ `-0.004`, CI `[-0.0125, 0.0000]`) | `92.5%` vs `91.7%` (Δ `+0.008`, CI `[-0.0042, +0.0250]`) | `93.8%` vs `95.8%` (Δ `-0.020`, CI `[-0.0517, +0.0033]`) |

#### Key Non-Gating Diagnostics (Reported Transparently)
- **Global linear placement (`med_ae` / `mae` vs `decoupled`):** `med_ae` did **not** improve statistically (`G2: 15/9, p = 0.154, mean_Δ = -0.039, med_Δ = +0.011`; `G3: 16/8, p = 0.076, mean_Δ = -0.166, med_Δ = +0.020`; `G4: 11/13, p = 0.729, mean_Δ = -0.051, med_Δ = -0.099`). The wave folded healthy lines on `G3 1000047` (`0.026 -> 2.05`) and `1000053` (`0.024 -> 1.62`), while repairing folded lines on `G3 1000054` (`1.69 -> 0.018`), `G4 1000058` (`1.63 -> 0.007`), and `G4 1000062` (`4.20 -> 0.47`).
- **Self-immunization (Gate 2 `shuffled` vs `frozen_sham`):** `shuffled` starved `K_wave` to `0.034` vs `0.45` fixed (`24/0`, true by construction) and protected `lam_err` (`0.0344 vs 0.0682`, `19/5`, `p = 0.0033`, `p_wilcoxon = 7.48e-5`), though immunity is partial (`shuffled lam_err` remains slightly above `decoupled` across all three gates: `0.0344 vs 0.0314`, `0.1094 vs 0.1055`, `0.1140 vs 0.1031`).
- **Carrier spectroscopy (exploratory):** `omega_n_active_planes` and `omega_max_angle_deg` are similar between `one_wave` and `shuffled` (e.g., G2 `3.75` planes and `~140°` in both) and do not discriminate true from scrambled bridges.

---

### Explicit Epistemic Guardrails & Non-Claims
1. **Pre-autonomous spring-floor reset (`t = 34.0`, `K_ar >= 0.35`):** Applied identically as an explicit matched pre-autonomous external-work intervention across all four arms. The "strictly continuous-time, zero-clamp, zero-work" claim applies strictly to the autonomous window `[82.0, 102.0]` (meaning a time-invariant ODE with zero schedule drift, not a physical energy measurement).
2. **`lam_err` gain $\neq$ global line placement gain:** Sharpening prime-scale logarithms does not guarantee improved global linear ruler straightness (`med_ae`/`mae`), whose sample mean was worse in all three gates (and whose G4 median paired difference was negative).
3. **Cross-place correspondence holdout scope:** "Held-out" refers strictly to `~20%` of sites masked out from cross-place coupling (`F_wave`, active-window `std(x_train)` / carrier mobility, wave gradients, `K_wave` updates). Held sites retain their within-place arithmetic edges, and the wave trains using shared site identity across the `~80%` training slice ("zero shared clues" means zero shared undirected pairs `{s, d}`, not unsupervised alignment discovery from scratch).
4. **Descriptive non-inferiority checks:** `arch_held` and `fin_held` non-inferiority gates are sample-mean margin checks (`>= decoupled - 0.05` and floor), not inferential non-inferiority tests; G4 bootstrap CIs reach/cross `-0.05` (`arch CI lo -0.0500`, `fin CI lo -0.0517`), with isolated world-level drops (`G3 1000046`, `G4 1000073`, `G4 1000058`).
5. **Per-world heterogeneity:** `held_trans >= 0.75` held in `22/24` (G2), `17/24` (G3), and `19/24` (G4) worlds — strong population signal, not universal per-world lock.
6. **Non-discriminative exploratory readouts:** Carrier spectroscopy does not separate true from scrambled pairings, and `shuffled < frozen_sham K_wave` holds by construction.
7. **Sampling structure:** The `24` worlds per gate are independent draws of random relabeling, noise/lie placement, holdout masks, and initial states on one arithmetic structure per modulus (`Z_30` or `Z_42`), not `24` distinct arithmetics.
8. **Lean 4 scope limits:** `PROVEN (Lean 4)` covers exact Cauchy-Lorentz curvature, scalar linear RK2 stability, premature vs. post-window Foundation CLR drift, warped-line phase drift, conditional continuous-time autonomous ascent (assuming the chain-rule decomposition), and conservative rank-1 null Holm-4 vs. Holm-6 bounds (not statistical power under an alternative and not unconditional discrete global convergence).
9. **Mathematical non-claims:** Zero claim toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeros of $\zeta(s)$, or a global adelic product formula across all places.
10. **Co-evolution control:** Whether co-evolving the wave alongside the two maps is necessary for out-of-sample `held_trans` (beyond fitting a wave post-hoc to settled `decoupled` outputs) remains untested and is the primary next control.
