# Experiment R-X17 Independent Cold Post-Run Audit (`AUDIT PASS WITH GUARDRAILS`)

Independent, read-only, cold-start cross-model audit performed by **Claude Opus 5.5 (`claudeAgent / claude-opus-5-5`, `effort: high`)** against immutable `ARCHIVE = 6392d532050ca740d73b3066a081516da1061ec2` (`ARCHIVE^ == PIN = c39b95513d1cb44ef1eb0de092b552ab6ebe5d72`), distinct from the pre-run Codex (`gpt-6.3-astra`) referee.

---

## Disposition & Severity Tally

- **Disposition:** **`AUDIT PASS WITH GUARDRAILS`**
- **Severity tally:** **`0 P0` | `0 P1` | `12 P2` (non-blocking)**
- **Filesystem cleanliness:** `0` modifications in both Platonic and Foundation worktrees, `0` new `__pycache__` or `.pytest_cache`.

---

## Independent Verification Receipts

### 1. Custody, Immutability & Hygiene
- `HEAD = 6392d532050ca740d73b3066a081516da1061ec2`, `HEAD^ = c39b95513d1cb44ef1eb0de092b552ab6ebe5d72` (`ARCHIVE^ == PIN`).
- Exact `7` result files added in `ARCHIVE`; `0`-byte diff on all `14` `BUNDLE_FILES` between `PIN` and `ARCHIVE`.
- `0`-byte diff on all `14` locked `R-X16` `BUNDLE_FILES` since `R-X16` `PIN` (`8a082485a9bd98125331c6a954d966df9d03c7d5`).
- All `14/14` per-file SHA-256 hashes and `pre_run_bundle_sha256 = 3fd31f9a88e1f8ff9ba4d4b53fbb0bd083b87e7bbc3438f77b45ab2378f4f024` verified independently.
- `(cd results/geometry_of_number/adiabatic_one_wave && shasum -a 256 -c receipts.sha256)`: `5/5 OK`.
- `0` absolute workstation path leaks across `experiments/geometry_of_number/adiabatic_one_wave*`, `results/geometry_of_number/adiabatic_one_wave/`, and inside `raw_arrays.npz`.
- Foundation worktree clean at `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`; zero seed leakage from exploratory scripts (`991xxx` and `R-X16` `900004–900006` only).

### 2. Lean 4 Formal Proof Packet (`PROVEN (Lean 4)`)
- `python3 -B` and `python3 -B -O` on `adiabatic_one_wave_proof/check.py`: **VERIFIED `10` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only**, exact receipt match; zero `sorry`, `admit`, `axiom`, `native_decide`, or `unsafe`.
- Scope limits verified: `rk2_midpoint_stability_iff` applies to the scalar linear test equation; `adiabatic_autonomous_ascent` assumes the continuous-time chain-rule derivative decomposition (empirically supported by `balance_err <= 4.33e-7` and `min_dF_post >= +3.65e-5`); `sign_test_holm_rank1_bounds_n24_vs_n12` establishes conservative rank-1 null binomial bounds, not statistical power under an alternative.

### 3. Clean-Room Statistical & Verdict Recomputation
- Independent clean-room Python script (no import of `score.py`; exact `Fraction` / `math.comb` sign tails, `1e-14` tie exclusion, step-down Holm-Bonferroni, deterministic `10,000`-resample bootstrap): **`52/52` checks PASS, `0` field mismatches** across all `4` gates × all primary and diagnostic tests (wins, losses, ties, `p_sign`, `p_holm`, `p_wilcoxon`, means, medians, CIs, and every summary mean).
- `score.evaluate_all_gates(raw)` reproduces archived `verdict.json` and `summary.json` byte-for-byte.
- Tightest margins (none a near-miss): `g3_lam_err_vs_decoupled` (`p_holm = 0.0113 < 0.05`), `g3_arch_noninferior_decoupled` (`+0.033` above floor), and `g4_fin_noninferior_decoupled` (`+0.030` above floor).

### 4. Independent `-B -O` Bit-Exact Spot Replay & `.npz` Array Verification
- Single-threaded BLAS pinned under `python3 -B -O` (`329s` total):
  - Gate 1: `z30` `1000001` (`22/22` scalar fields, `0` mismatches, byte-exact JSON) & `z42` `1000004` (`22/22` fields, `0` mismatches).
  - Gate 2 (`1000007`, `87` fields), Gate 3 (`1000031`, `66` fields), Gate 4 (`1000055`, `66` fields): **`0` scalar mismatches, byte-exact JSON**.
  - **`raw_arrays.npz`: `51/51` archived `.npy` array members byte-identical.**
  - Fréchet (`D=8, D=12`) and 4-symmetry gauge-invariance checks matched identically; `pytest` `10/10` passed.

### 5. Split Disjointness & Mid-Run Production Isolation (`78/78` Worlds)
- Independent split checker passed on all `78/78` production worlds (`0` shared undirected pairs before and after planted lies, exact edge partitioning, every lie genuinely false, exact `round(f * n_truth)` lie counts: `24`/`34` open and `30` clock on `Z_30`; `36` open and `37` clock on `Z_42`; exact `6`/`8` held sites; `0` cross-place held-answer exposure; disjoint from DEV and all prior seeds).
- Mid-run active-window isolation audit at `t = 66.0` on real production world `1000007` (held sites `[3, 4, 6, 11, 12, 22]`): perturbing held `x` and flipping held `Q` yielded **`0.0` change in `F_wave`, `0.0` held-site wave forces on `x` and `Q`, `0.0` change in `gOm`, and `0.0` change in training-only spread** across all three wave arms; one-step held differences contracted exactly `10×` when `dt` shrank `10×` (allowed within-place indirect coupling only).

---

## Per-World Diagnostic Autopsy & `12` Non-Blocking P2 Notes

1. **Descriptive non-inferiority vs. inferential CIs (`P2.1`):** `arch_held` and `fin_held` non-inferiority gates are point-estimate sample-mean margins (`mean >= decoupled - 0.05` and absolute floor). Gate 2 `arch_held` was identical in `24/24` worlds, while mean differences in Gate 3 (`arch -0.017`) and Gate 4 (`arch -0.017`, `fin -0.020`) have bootstrap `95%` lower bounds reaching/crossing `-0.05` (`G4 arch CI [-0.0500, +0.0067]`, `G4 fin CI [-0.0517, +0.0033]`), with isolated world-level drops (`G3 1000046` `arch 0.765 -> 0.529`; `G4 1000073` `arch 1.0 -> 0.72`; `G4 1000058` `fin 1.0 -> 0.72`).
2. **`lam_err` gain does not imply global linear placement gain (`P2.2`):** `med_ae` is bimodal (`~0.01` intact vs `1.5–4.6` folded). Mean `decoupled - one_wave` `med_ae` was negative in all three gates (`-0.039`, `-0.166`, `-0.051`), and G4 median paired diff was `-0.099` (`11W/13L`; correlation with `lam_err` gain `~0.2`). The wave folded healthy lines in `G3 1000047` (`0.026 -> 2.05`) and `1000053` (`0.024 -> 1.62`), while repairing folded lines in `G3 1000054` (`1.69 -> 0.018`), `G4 1000058` (`1.63 -> 0.007`), and `G4 1000062` (`4.20 -> 0.47`).
3. **Carrier spectroscopy is non-discriminative (`P2.3`):** Active planes and max eigenangle are comparable between `one_wave` and `shuffled` (e.g., G2 `3.75` planes and `~140°` in both); spectroscopy is exploratory only.
4. **Mechanistic link between `c_wave` and `K_wave` (`P2.4`):** Once `c_wave` separates true (`> 0.80`) from scrambled (`< 0.80`), `K_wave` amplification vs. starvation follows directly from `post_window_clr_dichotomy`; `c_wave` and out-of-sample `held_trans` carry the primary geometric evidence.
5. **Partial self-immunization (`P2.5`):** `shuffled K_wave < frozen_sham K_wave` (`24/0`) holds by construction (frozen sham holds `K_wave = 0.45`). The substantive protection signal is `lam_err` (`0.0344 vs 0.0682`, `19/5`, `p = 0.0033`), though immunity is partial (`shuffled lam_err` remains slightly above `decoupled` in all three gates: `0.0344 vs 0.0314`, `0.1094 vs 0.1055`, `0.1140 vs 0.1031`).
6. **Cross-place correspondence holdout scope (`P2.6`):** The wave learns from shared site identity on the `~80%` training sites (`24/30` on `Z_30`, `34/42` on `Z_42`); "zero shared clues" means zero shared undirected edges `{s, d}`, not unsupervised alignment discovery from scratch.
7. **Single arithmetic structure per modulus (`P2.7`):** The `24` worlds per gate are independent in random relabeling, noise draws, holdout masks, and initial states, not `24` distinct arithmetics.
8. **Untested post-hoc wave-fit control (`P2.8`):** Because no post-hoc control fits `Omega` to settled `decoupled` outputs, co-evolution has not yet been isolated as necessary for out-of-sample `held_trans` (whereas co-evolution IS tested on `lam_err` improvement over `decoupled`).
9. **Stale pre-run header/docstring wording (`P2.9`):** Already recorded in `REVIEW.md` (`AdiabaticOneWave.lean` header comments and `worlds.py:74` class docstring; `README.md` updated in post-run docs commit without touching any `BUNDLE_FILES`).
10. **Near-zero `K_min` margin (`P2.10`):** Strict positivity (`K_min > 0`) passes (`min ~1.2e-39`), reflecting effectively starved lie/scrambled bonds rather than bounded-away-from-zero springs.
11. **Lean scope boundaries (`P2.11`):** Scalar RK2 test equation, conditional continuous-time ascent, rank-1 null Holm bounds.
12. **Gate 1 sample size (`P2.12`):** `n = 3` worlds per modulus verifies deterministic second-order RK2 convergence (`ratio <= 0.2500`) on sampled worlds rather than a population-level guarantee.

---

## Epistemic Guardrails Enforced in Final Documentation

1. Explicitly document the matched **`t = 34.0`, `K_ar >= 0.35`** pre-autonomous spring-floor reset across all arms; scope "zero-clamp, zero-work" strictly to `[82.0, 102.0]` (meaning autonomous time-invariant ODE, not a physical energy measurement).
2. Clearly separate **`lam_err` sharpening** from **global line placement (`med_ae`/`mae`)**, reporting negative mean `med_ae` differences, the G4 negative median, and the fold/repair worlds.
3. Explicitly define **"held-out"** as held-out cross-place correspondence (`~20%` of sites), noting that held sites keep within-place clues and that training relies on shared site identity on the `~80%` training slice.
4. Report `arch_held` / `fin_held` non-inferiority as **descriptive sample-mean checks**, alongside bootstrap CIs and worst world-level drops.
5. Report per-world held-translation success rates (`>= 0.75` in `22/24` G2, `17/24` G3, `19/24` G4).
6. Note that carrier spectroscopy is exploratory/non-discriminative and `shuffled < frozen_sham K_wave` is by construction.
7. Clarify that `24` worlds per gate are independent relabelings/noise/holdout/init draws of one arithmetic structure per modulus.
8. Preserve exact Lean 4 scope limits (no global discrete convergence claim, no statistical power claim).
9. Preserve zero claim toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeros of $\zeta(s)$, or a global adelic product formula.
10. State clearly that necessity of co-evolution for `held_trans` awaits a post-hoc wave-fit control on settled `decoupled` states.
