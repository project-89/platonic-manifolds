# Experiment `R-J8` Independent Cold Post-Run Audit (`POST_RUN_REVIEW.md`)

- **Experiment:** `R-J8` (*Self-Timed Warp-Gated Wave-Crystal Capture & End-to-End Anonymous-Graph-to-Unordered-Cavity Prime Sieving*, slug `warp_gated_wave_sieve`)
- **Independent Cold-Start Auditor:** Read-only `gemini-4-neon` (`thought_level: "xhigh"`, [R-J8 Post-Run Independent Audit (Gemini Neon XHigh)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A94e53e4d-8415-4daf-971f-6bd2c9867b54%3Adelegate-task%3Arj8-postrun-audit-neon-xhigh))
- **Audit Verdict:** **`AUDIT PASSED WITH GUARDRAILS`** (**`0 P0 · 0 P1 · 7 P2`**)

---

## Story Emerging from the Audit

**What was being tested?**  
This experiment tested whether two purely physical wave-and-oscillator systems — with no neural networks, no pre-labeled training examples, and no hand-timed switches — can work together from start to finish to discover the number line and separate prime numbers from composite numbers on their own. The first organ takes a scrambled, corrupted network of hidden arithmetic relationships and tries to self-organize into an evenly spaced wave-crystal ruler; its central new mechanism is a self-timed warp gate that automatically holds its fine spacing locks quiet until the crystal finishes straightening itself out, instead of turning them on with a hardcoded stopwatch. The second organ is a completely jumbled box of unlabeled acoustic resonators of unknown physical scale; instead of receiving clean cheat-sheet pulses from an external teacher, it listens solely to the wave-train broadcast by the first organ, tunes itself blindly to the medium's wavelength, silences composite resonators through multi-bounce wave interference, and recognizes unseen primes and composites — including expanding its reach when both organs grow together and re-tuning itself when the surrounding medium suddenly stretches.

**Did the audit confirm integrity, and how did the experiment fare?**  
The cold-start, read-only audit confirmed every aspect of the experiment's integrity: its Git lineage, cryptographic receipts, formal Lean 4 mathematical proofs, anti-leakage seals, raw array consistency, multiple-testing statistics, and bit-exact deterministic reproducibility checked out with zero scientific flaws, hidden shortcuts, or provenance defects. Scientifically, the outcome came back honestly **mixed (partial)**: it delivered decisive breakthroughs on both core mechanisms and cleared nearly every pre-registered requirement, while missing two strict numerical floors by small margins traced to specific, completely diagnosable physical bottlenecks.

**Mechanically, why did the breakthroughs — and the two missed floors — happen?**  
- **Self-timed warp-gated capture closed the previous stopwatch failure:** Replacing the fixed early ramp with an autonomous projective-warp gate held the optical-lattice ripples dark until each crystal flattened its internal distortion, slashing the runaway groove slips that ruined both always-on ripples and fixed early timers, and clearing both downstream prime-detection and factor-recovery bars that the previous experiment missed.
- **Zero-oracle end-to-end two-organ bridge & physical error-correction:** Without a single supplied integer training pulse, the jumbled resonator box locked blindly onto its own physical scale, cleaned out every composite tube to recover the exact prime basis on every single test world, and acted as a natural resonant error-corrector that absorbed small crystal jitters while preserving four-to-fivefold sharper prime-wave fidelity than an open-loop crystal.
- **Two-organ causal horizon expansion:** Growing only the crystal or only the resonator box left composites built from larger primes completely indistinguishable from primes, whereas expanding *both* organs together snapped that newly covered prime band cleanly into view and pushed the blind horizon smoothly outward to the next prime tier right where formal geometry predicted.
- **First missed floor (early coarse-stage loss of the sparser multiplication channel):** On two worlds, the sparser tripling channel faded out during initial coarse settling *before* the self-timed warp gate even began running. Remarkably, the self-timed warp gate still rescued both of those worlds into spotless prime-and-factor rulers using the doubling channel alone (while the older fixed-clock and open-loop rivals both slipped badly on those exact worlds), so the strict structural floor asking for both multiplication channels to stay locked tripped even though downstream ruler capture succeeded. On a separate, non-overlapping pair of worlds, the warp gate ignited while the crystal origin still sat near the neighboring groove, leaving a small residual slip rate.
- **Second missed floor (inheriting crystal drift during the sudden medium stretch):** In the sudden medium-stretch test, the two-organ system beat every control and reached near-perfect prime selectivity in the typical world. However, because the shifted box mixed old-scale and new-scale tubes, that test tuned the second organ's carrier clock directly off the incoming crystal wave-train rather than using the wave-train only to pick a coarse frequency neighborhood and locking onto the physical tube bank itself. On two worlds where the first organ carried slight scale distortion, locking solely onto the wave-train copied that drift straight into the second organ's clock, nudging its sharp resonance comb off-pitch and pulling the twenty-four-world average just under the strict floor.

**Guardrails and what to try next.**  
All formal and empirical claims live strictly within finite resonator collections in convergent wave regimes and make zero claims toward analytic continuation to the critical line or unsolved theorems of prime distribution. The audit points directly to three clean physical refinements next: protect sparser multiplication channels during Stage-1 coarse settling before Stage 2 begins, tighten origin-capture margin as crystals scale to larger vertex counts, and during medium shifts use the incoming wave-train solely to bracket the coarse frequency basin while locking the fine carrier directly onto the resonator cloud.

---

## Technical Details & Receipts

### 1. Provenance, Git Lineage, Digest Integrity & Isolation Checks

| Audit Check | Target / Contract | Verified Result | Status |
|---|---|---|---|
| Locked `PIN` commit | `c07a48fdf261412e3cecc4a3a8fbfbbf8acb50f3` | [`verdict.json`](../../../results/geometry_of_number/warp_gated_wave_sieve/verdict.json) `git_head_at_run == PIN`, `git_clean_at_run == true` | **PASS** |
| Immutable `ARCHIVE` commit | `252f9c59066f9763c85864df982244a479f5a690` | `ARCHIVE^ == PIN` | **PASS** |
| Post-`PIN` code/proof drift | `git diff PIN..ARCHIVE --name-status` | **Empty outside `results/`** (`0` bytes code/protocol/Lean drift; adds only the `5` archive files) | **PASS** |
| `pre_run_bundle_sha256` (`12` `BUNDLE_FILES`) | `df57470efea6cac650af778e0c2101ef7bca5596f53a5a5846dccd42c010649d` | **Exact match** (`12/12` per-file SHA-256 digests match [`verdict.json`](../../../results/geometry_of_number/warp_gated_wave_sieve/verdict.json) and [`REVIEW.md`](REVIEW.md)) | **PASS** |
| [`receipts.sha256`](../../../results/geometry_of_number/warp_gated_wave_sieve/receipts.sha256) (`4` archive files) | `shasum -a 256 -c receipts.sha256` | **`4/4` OK** | **PASS** |
| Sealed seed namespaces (`>= 1500000`) | [`worlds.py`](worlds.py) & `../warp_gated_wave_sieve_dev/` | `assert_disjoint_splits()` verified; `0` confirmatory `1500xxx` references in dev scripts | **PASS** |
| Local path leak scan | Workstation home / volume / temp prefixes | **`0` matches** across code, proof, and JSON/SHA receipts | **PASS** |
| AST label & zero-oracle-pulse isolation | [`physics.py`](physics.py) & [`worlds.py`](worlds.py) | **`0`** solver label leaks; **`0`** `train_pulses` / `ep1_pulses` / `ep2_pulses` fields on E2E world dataclasses | **PASS** |
| Unit & invariant suite (`-B` & `-B -O`) | [`test_warp_gated_wave_sieve.py`](test_warp_gated_wave_sieve.py) | **`5/5` OK** under both `python3 -B` and `python3 -B -O` | **PASS** |
| Spot-check bit-exact `-B -O` replay | `1500101` (G2), `1500201` (G3), `1500301` (G4) | **`0.000e+00`** max row diff (`235` scalars) and **`0.000e+00`** max array diff (`9` arrays) | **PASS** |
| Full 72-world `-B -O` replay | `python3 -B -O run.py --verify-replay --workers 8` | **`[REPLAY VERIFIED BIT-EXACT] 4/4 archive artifacts match SHA-256 (elapsed=2186.8s)`** | **PASS** |

**Verified `receipts.sha256` digests:**
- `verdict.json`: `ea7a2b8292a987da3689ba821dd520ba63e62f36922ac1d6b0956bcd0d5179f9`
- `gate1_audit.json`: `00f97ab1e88096be2d82deb61f7e06aab868562b78bae00edaff13a45036aba3`
- `per_world.json`: `c6521e16e92d3f936aa7c347495476a645e37cd7d71ef2ddb37db7b1e5b0b3cb`
- `raw_arrays.npz`: `3a7aee495f975f8eab1b45c50f7602dd464edde334676d9bf27636ef7b9b4974`

### 2. Lean 4 Kernel Re-Verification & Code Alignment

Re-executed [`check.py`](../warp_gated_wave_sieve_proof/check.py) against pinned Foundation checkout (`18f6765b378fb3f6eda61cf53f9e10a4984bac7b`, `leanprover/lean4:v4.31.0-rc1`) under both `python3 -B` and `python3 -B -O`:
- Output (both modes): `VERIFIED 16 declarations, 0 sorry, standard axioms only.`
- Axiom dependencies: strictly $\subseteq \{\texttt{propext}, \texttt{Classical.choice}, \texttt{Quot.sound}\}$.
- [`WarpGatedWaveSieve.lean`](../warp_gated_wave_sieve_proof/WarpGatedWaveSieve.lean) SHA-256 (`0e882cec7491a68cbb98dbc33bf2cd78ae16b93af3b4d27387aaac7bd2741474`) and [`receipt.json`](../warp_gated_wave_sieve_proof/receipt.json) verified with zero drift, matching `muGate`, `eWarp` (`(1 - mu)^6`, `eWarp([log 2, log 3]) = 2.3671e-5 <= 5e-3` at `lam_gate = 0.05, lam_cap = 0.00055`), `gCap`, `cwGated`, `shiftedClrDrift`, `state_damped_warp_gated_autonomous_ascent`, `blind_cloud_carrier_scale_cancellation`, and `horizon_shift_53_to_67_concrete_witnesses` (`3599 = 59 × 61`, `5041 = 71²`) identically.

### 3. Clean-Room Raw-Array, Summary & Holm–Bonferroni Re-Derivation

- **Raw array consistency ([`raw_arrays.npz`](../../../results/geometry_of_number/warp_gated_wave_sieve/raw_arrays.npz) vs [`per_world.json`](../../../results/geometry_of_number/warp_gated_wave_sieve/per_world.json)):** `216/216` arrays strictly finite (`96` Gate 2 + `48` Gate 3 + `72` Gate 4). Clean-room recomputation of Gate-2 sieve & lie metrics, Gate-3 blind carrier locks & Euler/purity/F1/$\zeta_{\le 53}$ metrics, and Gate-4 `W = 68`, `W = 68 → D_max = 67`, and E2E medium-shift metrics yields **`0.000e+00`** maximum absolute discrepancy across all three gates.
- **`evaluate_all_gates` ([`score.py`](score.py)):** Bit-exact JSON match with `verdict.json` (`PARTIAL`, `2/4` gates passed, `45/47` literal checks passed, `16/16` primary Holm–Bonferroni tests passed).
- **Independent binomial sign-test & monotone step-down Holm–Bonferroni re-derivation (`16/16` PASS; all `16/16` also survive two-sided Holm at $p \le 1.076\times 10^{-4}$):**

| Gate | Primary Holm Test Tag | W / L / T | Mean Diff | Med Diff | `p_raw` (1s) | `p_holm` (1s) | `p_holm` (2s) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| G2 (Holm-5) | `g2_log_prime_vs_ungated_washboard` | `24 / 0 / 0` | `+0.52381` | `+0.53571` | `5.960e-8` | `2.980e-7` | `5.960e-7` | **PASS** |
| G2 (Holm-5) | `g2_med_dr_vs_open_loop_no_backaction` | `22 / 2 / 0` | `+0.18256` | `+0.00547` | `1.794e-5` | `1.794e-5` | `3.588e-5` | **PASS** |
| G2 (Holm-5) | `g2_log_prime_vs_frozen_k` | `24 / 0 / 0` | `+0.40774` | `+0.46429` | `5.960e-8` | `2.980e-7` | `5.960e-7` | **PASS** |
| G2 (Holm-5) | `g2_log_prime_vs_simple_leaky_pos` | `24 / 0 / 0` | `+0.52083` | `+0.53571` | `5.960e-8` | `2.980e-7` | `5.960e-7` | **PASS** |
| G2 (Holm-5) | `g2_log_prime_vs_repelled_irls_aff` | `23 / 1 / 0` | `+0.46429` | `+0.53571` | `1.490e-6` | `2.980e-6` | `5.960e-6` | **PASS** |
| G3 (Holm-5) | `g3_e2e_vs_ungated_washboard` | `24 / 0 / 0` | `+0.10330` | `+0.10713` | `5.960e-8` | `2.980e-7` | `5.960e-7` | **PASS** |
| G3 (Holm-5) | `g3_e2e_vs_repelled_irls` | `24 / 0 / 0` | `+0.16595` | `+0.15376` | `5.960e-8` | `2.980e-7` | `5.960e-7` | **PASS** |
| G3 (Holm-5) | `g3_e2e_vs_shuffled_spatial` | `24 / 0 / 0` | `+0.25769` | `+0.25902` | `5.960e-8` | `2.980e-7` | `5.960e-7` | **PASS** |
| G3 (Holm-5) | `g3_e2e_vs_no_multibounce` | `24 / 0 / 0` | `+0.30772` | `+0.30519` | `5.960e-8` | `2.980e-7` | `5.960e-7` | **PASS** |
| G3 (Holm-5) | `g3_e2e_vs_log_simple_leaky_pos` | `24 / 0 / 0` | `+0.45377` | `+0.60711` | `5.960e-8` | `2.980e-7` | `5.960e-7` | **PASS** |
| G4 (Holm-6) | `g4_horizon_w68_d67_vs_w56_d53` | `22 / 2 / 0` | `+0.41583` | `+0.51375` | `1.794e-5` | `5.382e-5` | `1.076e-4` | **PASS** |
| G4 (Holm-6) | `g4_horizon_w68_d67_vs_w56_d67_mismatch` | `21 / 1 / 2` | `+0.41042` | `+0.47125` | `5.484e-6` | `2.193e-5` | `4.387e-5` | **PASS** |
| G4 (Holm-6) | `g4_horizon_w68_d67_vs_w68_d53_mismatch` | `22 / 2 / 0` | `+0.42229` | `+0.52500` | `1.794e-5` | `5.382e-5` | `1.076e-4` | **PASS** |
| G4 (Holm-6) | `g4_e2e_shift_vs_unshifted_clr` | `24 / 0 / 0` | `+0.06144` | `+0.00029` | `5.960e-8` | `3.576e-7` | `7.153e-7` | **PASS** |
| G4 (Holm-6) | `g4_e2e_shift_vs_frozen_ep1` | `23 / 1 / 0` | `+0.90157` | `+0.98634` | `1.490e-6` | `7.451e-6` | `1.490e-5` | **PASS** |
| G4 (Holm-6) | `g4_e2e_shift_vs_shuffled_spatial` | `22 / 2 / 0` | `+0.41905` | `+0.44071` | `1.794e-5` | `5.382e-5` | `1.076e-4` | **PASS** |

---

### 4. Mechanical Forensics: Gates 2, 3, and 4 (`24`-World Taxonomies)

#### A. Gate 2 — Self-Timed Warp-Gated Capture (`9/10` checks, `5/5` Holm PASS; Closes `R-J7` Gate 2 Capability Floors)
- **Headline performance (`n = 24`):** `warp_gated_wave_clr` achieved **`log_prime_auroc = 0.9658` (`22/24 = 91.7%` exact `1.0000`, `>= 0.90` PASS)**, **`log_factor_acc = 0.9375` (`>= 0.80` PASS)**, **`med_dr = 0.000866 <= 0.010` PASS**, `lie_auroc = 0.9950`, `held_edge_acc = 0.9833`, `phase_slip_frac = 2/24 (8.3%)`, and `t_ignite ∈ [17.59, 23.75]` (`mean = 21.02s`, `0/24` `-1.0` sentinels) — improving substantially over `fixed_clock_rj7_clr` (`log_prime_auroc = 0.8616` [`18/24` exact `1.0`], `log_factor_acc = 0.7500`, `phase_slip_frac = 5/24 = 20.8%`), `open_loop_no_backaction_clr` (`med_dr = 0.006777` [`7.8×` worse], `log_prime_auroc = 0.8244` [`13/24` exact `1.0`, `10W/2L/12T`, `p_sign = 0.0193`]), and `ungated_washboard_clr` (`log_prime_auroc = 0.4420`, `100%` phase slips).
- **Exact disjoint 4-world non-ideal taxonomy (`20/24` worlds achieved BOTH `n_mult = 2` AND exact `1.0000 / 1.0000`):**
  1. **Missed floor (`mult_scaling_protection_floor`: `22/24 = 0.9167 < 0.95`) — Stage-1 `×3` extinction BEFORE Stage 2:** On `1500116` (`K_true_mean('×3') = 0.1630`, `exp(λ_×3) = 1.2363`) and `1500124` (`K_true_mean('×3') = 0.1914`, `exp(λ_×3) = 1.2318`, vertex `1` detached), Stage 1 extinguished the sparse `×3` channel *before* Stage 2 started (shared identically across all 5 CLR fork arms). Despite `n_mult = 1`, `warp_gated_wave_clr` **STILL achieved `log_prime_auroc = 1.0000` and `log_factor_acc = 1.0000`** (`med_dr = 0.0014, 0.0025`) on both worlds via `×2` alone, whereas `fixed_clock_rj7_clr` and `open_loop_no_backaction_clr` both slipped by `+3` (`auc = 0.3214 / 0.2500`).
  2. **Residual `+1` FK slips (`2/24`, both with `n_mult = 2`):** `1500105` (seeded offset `+2.293`, `t_ignite = 21.72`, `med(r - n) = +0.9961`, `auc = 0.5714`) and `1500107` (seeded offset `+1.031`, early `t_ignite = 17.89`, `med(r - n) = +0.9954`, `auc = 0.6071`).

#### B. Gate 3 — Zero-Oracle Two-Organ Bridge (`10/10` PASS) & `e2e_open_loop_clr` Cavity Error-Correction
- `e2e_warp_gated_clr` swept all `10/10` checks: `cloud_carrier_rel_err = 1.434e-5 <= 5e-4`, `ap_purity = 0.99888 >= 0.98`, **`basis_f1 = 1.00000` (`24/24` exact `1.0000`, `0` false positives)**, **`euler_4d_hard_auroc = 1.00000` (`24/24` exact `1.0000`)**, `euler_4d_smooth_auroc = 0.99978`, `zeta_rel_err = 0.000296` (`0.0296% <= 1.2%`), `graph_euler_auroc = 0.98214 >= 0.95` (`23/24` exact `1.0000`; single `+1`-shifted Organ-1 world `1500218` still emitted `{2..56}` so Organ 2 hit `basis_f1 = 1.0000` and `euler_4d_hard = 1.0000`), and `24W/0L` vs all `5` Holm-5 rivals (`p_holm = 2.980e-7`; diagnostic `18W/6L`, `p_sign = 0.0113` vs `e2e_fixed_clock_rj7_clr`).
- **Diagnostic `e2e_open_loop_clr`:** On `22/24` worlds, Organ 2's high-finesse Fabry–Pérot cavity acts as a physical quantization error-corrector absorbing `~0.007`-unit open-loop crystal jitter (`~1e-5` `ap_purity` micro-edges), while on `2/24` tail-warp worlds (`1500211` missing `p = 37`, `1500224` missing `p ∈ {37, 41, 53}`, `4d_hard = 0.7174`), open-loop warp escapes Organ 2's Airy linewidth, inflating mean `zeta_rel_err` **`4.76×`** (`0.001408` vs `0.000296`) and lowering mean `e2e_score` (`0.99508` vs `0.99525`).

#### C. Gate 4 — `2 × 2` Causal Horizon Expansion (`4/4` PASS) & Gate-4B Medium-Shift Root Cause (`4/5` checks)
- **Sub-panel 4A (`2 × 2` Horizon Rescue on `[3481..4488]` `59/61/67`-composites like `3599 = 59 × 61`):**
  - `e2e_w56_d53 = 0.4865`, `e2e_w56_d67_mismatch = 0.4919`, `e2e_w68_d53_mismatch = 0.4800` (all at chance) vs **`e2e_w68_d67 = 0.9023 >= 0.88` PASS** (`median = 1.0000`, `17/24` exact `1.0000`, `ap_purity = 0.99893`, `basis_f1 = 0.98226 >= 0.95`, beating all `3` causal controls at $p_{\mathrm{Holm}} \le 5.38\times 10^{-5}$), while shifting the new `>=71`-rough blind horizon `[5041..6499]` (`5041 = 71²`) cleanly to chance (`0.5116`). (`3/24` `W = 68` crystals `1500303, 312, 316` had high-`n` top-tail detachments omitting `[59, 61, 67]`, and `9/24` had `+1` slips of which `5` still hit `1.0000` on `band_59_67`.)
- **Sub-panel 4B (End-to-End Medium Shift $\lambda_1 \to 1.37\lambda_1$, `ZERO` oracle pulses):**
  - Beat all `3` Holm rivals (`24W/0L` vs `unshifted`, `23W/1L` vs `frozen_ep1`, `22W/2L` vs `shuffled_spatial`, $p_{\mathrm{Holm}} \le 5.38\times 10^{-5}$), reaching **`median` selectivity `0.9863`** (`median ep2_basis_f1 = 1.0000`, `median ep2_euler_smooth = 1.0000`, `21/24` worlds `>= 0.95` selectivity, `mean ep2_euler_hard = 0.9383`).
  - **Missed floor (`e2e_shift_ep2_euler_smooth_and_purity_floor`: `mean ep2_ap_purity = 0.8930 < 0.94`, `mean ep2_euler_smooth = 0.9331 < 0.94`):** Driven entirely by locking $\hat{\omega}_1, \hat{\omega}_2$ directly onto Organ 1's wave-train (`run.py:354-355`) instead of refining on `sw.tubes`: `2` Organ-1 scale-distorted worlds (`1500316` `om2_err = +0.00389`, `1500323` `om2_err = +0.00532`) + `1` mild slope drift (`1500324` `om2_err = -0.00025`) detuned Organ 2's carrier comb (`22/24` worlds excluding `1500316, 323` average `ep2_ap_purity = 0.9742`, `ep2_basis_f1 = 0.9929`, `ep2_euler_smooth = 0.9687`).

---

### 5. Mandatory Non-Blocking Interpretive Guardrails (`0 P0 / 0 P1 / 7 P2`)

1. **`P2-1` (Convergent half-plane & finite-$D_{\max}$ scope):** All logarithmic Dirichlet and Euler-product claims hold strictly for finite resonator bases ($p \le D_{\max} = 53$ or $67$) in convergent half-planes ($\sigma = 2.0, \sigma_e = 1.55 > 1, \sigma_\zeta = 1.25 > 1$), dropping to chance (`0.4865` / `0.5116`) past $D_{\max}$. Make zero claims toward PNT, analytic continuation to $\mathrm{Re}(s) = 1/2$, or nontrivial $\zeta(s)$ zeros.
2. **`P2-2` (Fixed-field Lyapunov ascent vs contractive non-gradient multi-bounce flow & shifted nucleation floor):** `state_damped_warp_gated_autonomous_ascent` and fixed-field shifted-CLR audit `MonotoneOn` free-capital ascent, whereas the coupled multi-bounce Dirichlet cavity is a contractive ($|\Psi_K| \le 0.5819 < 1$), $\mathcal{O}(dt^2)$ RK2-convergent non-gradient feedback flow, and `k_obs = 0.015` maintains a small dark floor ($K_w \approx 0.004\text{--}0.011 \ll 0.20$) prior to warp-gated ignition.
3. **`P2-3` (Exact scope of zero trial division):** Organ-1's logarithmic $\chi^{(2)}$ sieve, Organ-2's multi-bounce echo, and Organ-2's passive 4-digit/graph Euler readouts perform **zero** pairwise trial division (`r_n / r_d`, `L_a / L_b`, or `X_test / L_a`), whereas Organ-1's diagnostic `lin_prime_auroc` comparator uses `rv / rc` and Organ-2's cavity settling evaluates physical boundary standing-wave phase `2*pi * p_act / tubes` on incoming crystal wave-train pulses.
4. **`P2-4` (Transparent Gate-3 `e2e_open_loop_clr` reporting):** Always report `e2e_open_loop_clr` (`e2e_score = 0.99508`, `22/24` micro-wins of `~1e-5`, `2/24` prime-basis dropouts, `4.76×` higher `zeta_rel_err = 0.001408 vs 0.000296`) alongside `e2e_warp_gated_clr` (`0.99525`, `24/24` exact `basis_f1 = 1.0000`) to document Organ 2's physical resonant quantization error-correction.
5. **`P2-5` (Gate-2 Stage-1 `×3` sparsity & Gate-4A `W = 68` scaling fragility):** Report `R-J8` strictly as **`PARTIAL` (`2/4` gates, `45/47` checks, `16/16` Holm tests)**; note that `mult_locked_frac = 22/24 = 0.9167 < 0.95` came from Stage-1 `×3` extinction prior to Stage 2 (with `warp_gated_wave_clr` still scoring `1.0000` on both `n_mult = 1` worlds, disjoint from `2/24` `+1` slips), and that `W = 68` increased standalone Organ-1 slips (`9/24`) and high-`n` tail detachments (`3/24`).
6. **`P2-6` (Gate-4B wave-train carrier lock & minor metadata notes):** Attribute Sub-panel 4B's missed mean floor (`0.8930 / 0.9331 < 0.94`, median selectivity `0.9863`) to locking $\hat{\omega}_1, \hat{\omega}_2$ directly on Organ 1's wave-train rather than refining on `sw.tubes`; note `raw_arrays.npz` stores `216` arrays (`9 × 24`) and `physics.py` doc comments mention `0.0005` alongside active `lam_cap = 0.00055`.
7. **`P2-7` (Bit-exact replay custody):** Both the independent cold auditor's single-worker `-B -O` spot replays (`1500101, 1500201, 1500301`, `0.000e+00` diff) and the full 72-world 8-worker `python3 -B -O run.py --verify-replay` run (`4/4` archive SHA-256 match in `2186.8s`) passed bit-exact.
