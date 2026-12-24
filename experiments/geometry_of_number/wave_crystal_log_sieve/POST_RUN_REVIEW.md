# Experiment `R-J7` Independent Cold Post-Run Audit (`POST_RUN_REVIEW.md`)

- **Experiment:** `R-J7` (*Closed-Loop Wave-Crystal Co-Evolution & Logarithmic Dirichlet Scale-Wave Interference*, slug `wave_crystal_log_sieve`)
- **Independent Cold-Start Auditor:** Read-only `gemini-4-neon` (`thought_level: "xhigh"`, [R-J7 Post-Run Independent Audit (Gemini Neon XHigh)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Aa56a853d-0efa-4723-926b-f20a36c19991%3Adelegate-task%3Arj7-postrun-audit-neon-xhigh))
- **Audit Verdict:** **`AUDIT PASSED WITH GUARDRAILS`** (**`0 P0 · 0 P1 · 6 P2`**)

---

## Story Emerging from the Audit

**What we were testing.**  
This experiment set out to close two open physical bottlenecks from the previous wave-sieve study, while staying strictly inside pure coupled-oscillator and wave physics with no neural networks, no training, and no shortcut arithmetic. The first door asked whether a self-adjusting crystal built from anonymous, heavily corrupted relationship graphs could flatten out its own built-in geometric bend by co-evolving in a live feedback loop with a smooth standing light wave — reading the hidden integer ruler straight off the live wave crests, without ever calling an offline matrix solver afterward. The second door asked whether a completely scrambled, unlabeled cloud of physical resonators could isolate the prime numbers purely by letting waves bounce around the whole cloud on a logarithmic pitch scale — where multiplying lengths becomes simply adding wave frequencies — and then recognize unseen larger prime and composite pulses purely through collective wave interference, never dividing a test pulse by a resonator length, even after the surrounding physical medium suddenly stretches to a new scale.

**Did the audit confirm the results, and how did each door fare?**  
Every provenance record, mathematical proof, cryptographic digest, raw measurement array, statistical test, and deterministic replay checked out completely with zero integrity defects or code drift. The formal machine-checked proofs compiled cleanly with no unverified gaps, and every single archived summary matched independent recomputation from the raw data to exact precision. Scientifically, the overall outcome is legitimately mixed — a clean sweep on the mathematical laws and on the second door, paired with an honest partial result on the first door. The second door passed every single pre-registered requirement: the scrambled resonator cloud isolated the prime basis with near-perfect purity and completeness, faithfully reconstructed the truncated collective prime wave, cleanly separated unseen larger primes from smooth composites and hard semiprimes without trial division, transparently dropped to pure guesswork on composites made solely of factors beyond the largest resonator in the cloud, and rapidly re-locked after the medium suddenly shifted. On the first door, the closed-loop wave-crystal beat every rival — including the open-loop causal control and a repulsion-stabilized offline matrix solver — on every pre-registered statistical comparison, protected every multiplicative channel across every world, and achieved razor-sharp median ruler accuracy. However, it fell short of two pre-registered average accuracy floors on downstream prime and factor detection because a minority of worlds failed to lock onto the true integer zero.

**Mechanically, why did the breakthroughs and the remaining tail happen?**  
- **On the second door, switching from a length-ordered chain of pipes to a scrambled logarithmic multi-bounce cavity removed the old physical shadowing trap completely.** Because every resonator feeds into and listens to the same order-blind collective wave field, composites get extinguished by the combined sum-frequency echo of their smaller prime factors regardless of how the resonators are shuffled, while primes hear silence and stay bright. The living bond threshold suppresses faint background clutter far more cleanly than linear leaky rivals, giving dramatically cleaner prime-wave fidelity; the only tiny trade-off is that on a handful of worlds, the very largest prime sitting right at the upper boundary of the resonator bank receives so few matching incoming pulses that its net signal dips just under the strict noise-rejection cutoff and dims out.
- **On the first door, tracing the live settling trajectory across all worlds revealed the exact physical culprit behind the missed averages — and ruled out the competing suspect.** Occasional lone points knocked loose at the boundary did not cause the shortfall; those worlds still achieved spotless prime and factor scores. Instead, almost every underperforming world was caused by a classic washboard trapping effect when the standing-wave ripples switched on too early. During the opening phase of fine settling, the crystal is still un-curving from the gentle projective bend left over from coarse crystallization while the wave origin slides steadily toward zero. On worlds that started slightly straighter, the crystal crossed comfortably inside the true zero groove before the optical-lattice ripples turned on, and then snapped cleanly onto the exact integer marks. On worlds that started with a stronger bend, the crystal was still sitting past the halfway ridge when the ripples ramped up. Because the full optical-lattice ripple force is vastly stiffer than the gentle pull toward zero, turning it on prematurely trapped intact crystals cleanly one groove over, or stalled crystals that straddled the halfway ridge in mid-transit. Only one world out of the entire batch suffered an earlier structural split where the crystal broke into two misaligned chains.

**Guardrails and what to try next.**  
Downstream write-ups must keep the mixed verdict front and center, preserve exact separation between median lock quality and the missed average floors on the first door, state clearly that the collective wave sieve operates strictly within the smooth-factor horizon of the finite resonator bank in the convergent regime (with no claims about analytic continuation or the critical line), and note the honest trade-off between strict noise-rejecting purity and rare upper-edge prime dimming compared with threshold-free linear dynamics. The clearest physical next step for the first door follows straight from the trajectory trace: keep the standing-wave washboard off — or gate its turn-on on autonomous projective-warp decay — until the crystal has relaxed comfortably inside the true zero basin, rather than ramping the ripples on a fixed early clock.

---

## Technical Details & Receipts

### 1. Provenance, Git History, Digest Integrity & Isolation Checks

| Check | Target / Reference | Audit Result |
|---|---|---|
| Locked `PIN` commit | `c4bafccf806beb6b38e5883e8d63b6835abb5e57` | Verified ([`verdict.json`](../../../results/geometry_of_number/wave_crystal_log_sieve/verdict.json) `git_head_at_run` exact match, `git_clean_at_run == true`) |
| Locked `ARCHIVE` commit | `1da8b0e67e44faee0066be16c414655d302c8067` | Verified (`ARCHIVE^ == PIN`) |
| Post-`PIN` code/proof drift | `git diff PIN..ARCHIVE -- wave_crystal_log_sieve wave_crystal_log_sieve_proof` | **Empty (`0` bytes changed)**; `ARCHIVE` adds only the `5` files in `results/geometry_of_number/wave_crystal_log_sieve/` |
| `pre_run_bundle_sha256` (`12` `BUNDLE_FILES`) | `4965585a14be7461f68f41287798757c57129f208c5fd2240d1bd6fdc1c0b3b3` | **Exact match** (`12/12` per-file SHA-256 digests match [`verdict.json`](../../../results/geometry_of_number/wave_crystal_log_sieve/verdict.json) and [`REVIEW.md`](REVIEW.md)) |
| `receipts.sha256` (`4` archive files) | [`receipts.sha256`](../../../results/geometry_of_number/wave_crystal_log_sieve/receipts.sha256) | **`4/4` OK** (`shasum -a 256 -c` + independent Python SHA-256) |
| Sealed seed namespaces (`>= 1400000`) | [`worlds.py`](worlds.py) & `../wave_crystal_log_sieve_dev/` | Disjointness verified (`assert_disjoint_splits()`); `0` confirmatory `1400xxx` references in dev scout scripts |
| AST label-isolation audit | `5` solver functions in [`physics.py`](physics.py) | **`0`** label/oracle identifier references (`settle_closed_loop_wave_crystal`, `solve_repelled_irls_oracle`, `lock_carrier_wave`, `evolve_log_dirichlet_cavity`, `evolve_spatial_cascade_baseline`) |
| Unit & invariant suite (`-B` & `-B -O`) | [`test_wave_crystal_log_sieve.py`](test_wave_crystal_log_sieve.py) | **PASS** under both `python3 -B` and `python3 -B -O` |
| Spot-check bit-exact `-B -O` replay | Gate 3 (`1400201`), Gate 4 (`1400301`) via [`run.py`](run.py) | **`0.000e+00`** max row diff and **`0.000e+00`** max array diff |
| Full 72-world `-B -O` replay | `python3 -B -O run.py --verify-replay --workers 8` | **`[REPLAY VERIFIED BIT-EXACT] 4/4 archive artifacts match SHA-256 (elapsed=1461.5s)`** |

**Verified `receipts.sha256` digests:**
- `verdict.json`: `320ab868e7a0d0c401d03e59c1b2a79f3686383c36db61889371b65de2eb84ba`
- `gate1_audit.json`: `18ec23954bc69b47e993a2fbdd138fcbc97667c687e77dfd81a55fc907ce9170`
- `per_world.json`: `ed7b77fab4d438e0f98efd55a6adaa1f66e62f0dde33afe7c239872c32a0f6bf`
- `raw_arrays.npz`: `a14024667306a20cc3bdf0095372fc0703a0598429038afa6bc2b9131838b448`

### 2. Lean 4 Kernel Re-Verification

Re-executed [`check.py`](../wave_crystal_log_sieve_proof/check.py) against pinned Foundation checkout (`18f6765b378fb3f6eda61cf53f9e10a4984bac7b`, `leanprover/lean4:v4.31.0-rc1`) under both `python3 -B` and `python3 -B -O`:
- Output (both modes): `VERIFIED 15 declarations, 0 sorry, standard axioms only.`
- Axiom dependencies: strictly $\subseteq \{\texttt{propext}, \texttt{Classical.choice}, \texttt{Quot.sound}\}$.
- [`WaveCrystalLogSieve.lean`](../wave_crystal_log_sieve_proof/WaveCrystalLogSieve.lean) SHA-256 (`d9e8a2ec83d72d9fdf2532c0af6040b2b52e2e29b06a84eb23bb2090b2c9130b`) and [`receipt.json`](../wave_crystal_log_sieve_proof/receipt.json) verified with zero drift.

### 3. Independent Summary, Raw-Array Consistency & Statistical Re-Derivation

- **Raw array consistency ([`raw_arrays.npz`](../../../results/geometry_of_number/wave_crystal_log_sieve/raw_arrays.npz) vs [`per_world.json`](../../../results/geometry_of_number/wave_crystal_log_sieve/per_world.json)):** `168/168` arrays strictly finite (`24 × 3` Gate 2, `24 × 2` Gate 3, `24 × 2` Gate 4). Recomputing Gate-2 sieve & lie metrics (`eval_log_dirichlet_chi2_sieve`, `_auroc_pos_neg`) and Gate-3/Gate-4 absorptance purity & basis F1 directly from `raw_arrays.npz` yields **`0.000e+00`** maximum absolute difference across all three gates.
- **`evaluate_all_gates` ([`score.py`](score.py)):** Bit-exact JSON match with `verdict.json` (`PARTIAL`, `3/4` gates passed, `42/44` literal checks passed, `14/14` primary Holm–Bonferroni hypothesis tests passed).
- **Independent binomial sign-test & monotone step-down Holm–Bonferroni re-derivation:** Exact `0.0` difference on every `wins`, `losses`, `ties`, `p_raw`, and `p_holm` across Gate 2 (Holm-5), Gate 3 (Holm-5), and Gate 4 (Holm-4).

#### Confirmatory Gate Scorecard (`42/44` checks, `3/4` gates, `14/14` Holm tests)

| Gate | Status | Checks | Primary Holm Family | Capability / Structural Floors |
|---|---|---:|---|---|
| **Gate 1** — First Laws & ODE Convergence ([`gate1_audit.json`](../../../results/geometry_of_number/wave_crystal_log_sieve/gate1_audit.json)) | **PASS** | `18/18` | — | First laws `<= 1.83e-15`; WC `K_min = 3.81e-3`, `work_auto = 0.0`, `balance_err = 3.17e-5` (`dt/8`; `prod_dt = 4.22e-3`), `min_dF_auto = +6.24e-4`, `refine_ratio = 0.2349`; Log-Dirichlet `work_auto = 0.0`, `max_psi_abs = 0.5800 <= 0.85`, `balance_err = 1.53e-6`, `min_dF_auto = +0.4168`, `refine_ratio = 0.2490` |
| **Gate 2** — Door 1: Closed-Loop `Wave ↔ Crystal` (`ZERO` Schur) + Log $\chi^{(2)}$ Sieve (`n = 24`) | **FAIL** (`8/10`) | `8/10` | **`5/5` PASS** (`p_holm <= 0.0169`) | **PASS (`3/5`):** `median(med_dr) = 0.00103 <= 0.025`, `mean(lie_auroc) = 0.9936 >= 0.96`, `mult_locked_frac = 1.00 >= 0.90`. **MISS (`2/5`):** `mean(log_prime_auroc) = 0.8170 < 0.88` (`median = 1.0000`), `mean(log_factor_acc) = 0.6563 < 0.72` (`median = 1.0000`) |
| **Gate 3** — Door 2: Unordered 300-Resonator Log-Dirichlet Cavity & $\zeta_{\le 53}$ (`n = 24`) | **PASS** | `9/9` | **`5/5` PASS** (`24/24` wins vs all `5` rivals; `p_holm = 2.98e-7`) | `mean(carrier_rel_err) = 1.02e-5 <= 5e-4`, `mean(ap_purity) = 0.99891 >= 0.98`, `mean(basis_f1) = 0.99462 >= 0.96`, `mean(zeta_rel_err) = 0.00118 <= 0.015` (`median = 0.000226`), `max_psi_abs = 0.5813` |
| **Gate 4** — Door 2: Zero-Division 4-Digit Euler Sieve & Unordered Medium Shift (`n = 24`) | **PASS** | `7/7` | **`4/4` PASS** (`24/24` wins vs all `4` rivals; `p_holm = 2.38e-7`) | `mean(static_4d_hard_semiprime_euler) = 0.99423 >= 0.96`, `mean(ep2_euler_smooth_auroc) = 0.99959 >= 0.93`, `mean(ep2_ap_purity) = 0.98188 >= 0.93` (`ep2_basis_f1 = 0.99846`, `ep2_euler_hard = 0.99819`); honest `>53`-rough horizon diagnostic `0.46219` |

#### Independent Primary Holm–Bonferroni Table (`14/14` PASS)

| Gate | Comparison (`closed_loop` / `log_dirichlet_clr` vs rival) | W / L / T | `mean_a` vs `mean_b` | `mean_diff` | `p_raw` (sign) | `p_holm` | `p_wilcoxon` |
|---|---|---:|---:|---:|---:|---:|---:|
| G2 | vs `open_loop_no_backaction_clr` (`log_prime_auroc`) | `17 / 5 / 2` | `0.8170` vs `0.5327` | `+0.2842` | `8.450e-3` | `1.690e-2` | `3.237e-4` |
| G2 | vs `frozen_k` (`log_prime_auroc`) | `19 / 5 / 0` | `0.8170` vs `0.5268` | `+0.2902` | `3.305e-3` | `9.916e-3` | `1.848e-4` |
| G2 | vs `simple_leaky_pos` (`log_prime_auroc`) | `20 / 3 / 1` | `0.8170` vs `0.4554` | `+0.3616` | `2.441e-4` | `1.221e-3` | `5.081e-5` |
| G2 | vs `simple_leaky_ac` (`log_prime_auroc`) | `18 / 6 / 0` | `0.8170` vs `0.5208` | `+0.2961` | `1.133e-2` | `1.690e-2` | `8.242e-4` |
| G2 | vs `repelled_irls_aff` (`log_prime_auroc`) | `19 / 4 / 1` | `0.8170` vs `0.4896` | `+0.3274` | `1.300e-3` | `5.199e-3` | `1.953e-4` |
| G3 | vs `shuffled_spatial_waveguide_clr` (`selectivity`) | `24 / 0 / 0` | `0.9968` vs `0.6434` | `+0.3534` | `5.960e-8` | `2.980e-7` | `5.960e-8` |
| G3 | vs `sorted_spatial_waveguide_clr` (`selectivity`) | `24 / 0 / 0` | `0.9968` vs `0.8416` | `+0.1552` | `5.960e-8` | `2.980e-7` | `5.960e-8` |
| G3 | vs `no_multibounce_log_clr` (`selectivity`) | `24 / 0 / 0` | `0.9968` vs `0.3889` | `+0.6078` | `5.960e-8` | `2.980e-7` | `5.960e-8` |
| G3 | vs `log_simple_leaky_pos` (`selectivity`) | `24 / 0 / 0` | `0.9968` vs `0.8706` | `+0.1262` | `5.960e-8` | `2.980e-7` | `5.960e-8` |
| G3 | vs `log_frozen_uniform` (`selectivity`) | `24 / 0 / 0` | `0.9968` vs `0.0773` | `+0.9195` | `5.960e-8` | `2.980e-7` | `5.960e-8` |
| G4 | vs `log_dirichlet_unshifted_clr` (`ep2_selectivity`) | `24 / 0 / 0` | `0.9902` vs `0.9348` | `+0.0554` | `5.960e-8` | `2.384e-7` | `5.960e-8` |
| G4 | vs `frozen_after_epoch1` (`ep2_selectivity`) | `24 / 0 / 0` | `0.9902` vs `2.36e-7` | `+0.9902` | `5.960e-8` | `2.384e-7` | `5.960e-8` |
| G4 | vs `shuffled_spatial_shift_clr` (`ep2_selectivity`) | `24 / 0 / 0` | `0.9902` vs `0.6323` | `+0.3579` | `5.960e-8` | `2.384e-7` | `5.960e-8` |
| G4 | vs `online_log_simple_pos` (`ep2_selectivity`) | `24 / 0 / 0` | `0.9902` vs `0.8858` | `+0.1044` | `5.960e-8` | `2.384e-7` | `5.960e-8` |

---

### 4. Mechanical Forensics: Gate 2 (`24/24` World Taxonomy) & Door 2 Diagnostics

#### A. Gate 2 Exact 24-World Failure Taxonomy (`per_world.json` + `raw_arrays.npz` + Stage-2 Trace)

| Regime | Count | Seeds | `med_dr` Range | `log_prime_auroc` / `log_factor_acc` | `lie_auroc` / `held_edge_acc` | Root Mechanical Cause |
|---|---:|---|---:|---|---|---|
| **Perfect lock (`0` ejections)** | `13/24` | `1400102, 104, 106, 107, 110, 112, 114, 117, 118, 119, 121, 122, 124` | `0.00034..0.00319` (`max_dr <= 0.0090`) | **`1.0000` / `1.0000`** | `1.0000` / `1.0000` | Pre-ramp relaxation enters `k=0` basin (`|med_e(13.0)| < 0.50`) before washboard lock |
| **Perfect lock + `1` ejected boundary vertex (`n = 1`)** | `2/24` | `1400115`, `1400120` | `0.00128`, `0.00029` (`max_dr = 56.0, 102.7`) | **`1.0000` / `1.0000`** | `0.9877–0.9898` / `0.9333–1.0000` | Vertex `n=1` ejected, but `n=1` is outside sieve support (`r >= 1.6`, test `[25..56]`) — **proves single boundary vertex ejection did NOT cause the Gate-2 floor miss** |
| **`+1`-trough Frenkel–Kontorova phase slip** | `6/24` | `1400101, 105, 108, 109, 111, 113` | `0.9568..0.9993` (`OL_med = +1.55..+2.14`) | `0.3214..0.7143` / `0.0000..0.2500` | `1.0000` / `1.0000` (`0` ejections) | Stronger Stage-1 projective warp left `med_e(t=13.0) > +0.50`; optical-lattice washboard ($A k_w^2 \approx 7.0\times 10^4 \gg \kappa_0 \approx 1.83$, ratio $\approx 3.8\times 10^4$) reversed `u_w` and trapped the intact crystal in the `+1` trough |
| **`+0.5` washboard saddle-ridge stall** | `2/24` | `1400103`, `1400116` | `0.3528`, `0.4532` (`1400116` also `n=46` ejected) | `0.4643` / `0.0000–0.2500` | `0.9816–1.0000` / `1.0000` | At `t=13.0`, crystal straddled the `+0.5` separatrix (`e[0]=+0.129, e[55]=+0.808` on `1400103`), pulling opposite ends toward `0` vs `+1` while `281×` `eta_uw` damping froze origin motion mid-transit |
| **Stage-1 split-chain domain defect** | `1/24` | `1400123` | `11.171` (`OL_med = -12.72`) | `0.3571` / `0.0000` | `0.8865` / `0.7333` | Stage-1 crystallized into two misaligned sub-chains (`1..26` near `n+2`, `29..56` near `n-11.6`, broken around `n=27,28`) |

**Direct Stage-2 trajectory confirmation (`t = 0.0 → 13.0 [ramp_start] → 19.0 [ramp_end] → 27.0 [final]`):**

| Seed | Outcome | `med_e(t=0)` | `max_add_lam(0)` | `med_e(t=13.0)` | `med_e(t=19.0)` | `med_e(t=27.0)` | Trajectory Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `1400102` | Perfect lock | `+2.4185` | `0.03191` | **`+0.4319` (`< 0.50`)** | `+0.0522` | **`+0.0006`** | Inside `k=0` basin at `t=13.0` → snaps to `0` |
| `1400101` | `+1` FK slip | `+3.7049` | `0.05490` | **`+0.7531` (`> 0.50`)** | `+0.9157` | **`+0.9993`** | Above `+0.50` separatrix at `t=13.0` → pulled UP into `+1` trough (`u_w` reverses `-0.9751 → -0.9865`) |
| `1400103` | Saddle stall | `+2.3456` | `0.03839` | **`+0.5766` (`e[0]=+0.13, e[55]=+0.81`)** | `+0.4668` | **`+0.3528`** | Straddles `+0.50` ridge at `t=13.0` → stalls mid-transit under `281×` `u_w` damping |

*(On Gate-2 `med_dr` diagnostics, `closed_loop_wave_clr` beats `open_loop_no_backaction_clr` **`24/24`** (`0.00103` vs `0.99966`, $p = 5.96 \times 10^{-8}$) and `repelled_irls_aff` **`23/24`** (`0.00103` vs `5.0749`, $p = 1.49 \times 10^{-6}$). Every single Gate-2 loss against all `5` primary rivals occurred exclusively inside the `9` tail worlds above.)*

#### B. Door 2 (Gates 3 & 4) Edge-Prime Forensics & Diagnostic Rivals

- **Gate 3 (`d_max = 53`, `20/24` worlds `basis_f1 = 1.0000`, `0` false positives across all `24/24` worlds):** All `4` worlds with `basis_f1 = 0.96774` (`1400209, 1400210, 1400220, 1400222`) had a single false negative at the boundary prime **`p = 53`** (`ap[53] = 0.049, 0.150, 0.301, 0.000`). Finite-sample pulse fluctuation at density `1/53` minus the `~0.058` multi-bounce spectral sidelobe pushed `net_cv[53]` (`0.0595, 0.0677, 0.0775, -0.0010`) below the shifted-CLR critical threshold $4 / r_{\mathrm{cav}} = 4 / 46 = 0.08696$. On `1400222` (`ap[53] = 0.0`), losing the `p = 53` factor dropped `euler_4d_hard_auroc` to `0.86185` (median across all 24 worlds remains `1.00000`, mean `0.99423`).
- **Gate 4 (`d_max = 45`, `23/24` worlds `ep2_basis_f1 = 1.0000`, `0` false positives across all `24/24` worlds):** The sole non-unit world (`1400316`, `ep2_basis_f1 = 0.96296`) had a single false negative at the upper boundary prime **`p = 43`** (`ap[43] = 0.015`). Shifted CLR achieved `ep2_basis_f1 = 1.0` on `23/24` worlds vs `7/24` for `log_dirichlet_unshifted_clr` (whose `ep2_ap_purity` dropped as low as `0.51625`).
- **Transparent Gate-3 Diagnostic Rivals:**
  - `log_dirichlet_clr` vs `log_simple_leaky_ac`: CLR wins **`24/24`** on `ap_purity` (`0.99891` vs `0.99765`, $p = 5.96 \times 10^{-8}$), **`24/24`** on `zeta_rel_err` (`0.00118` vs `0.00995`, **`8.4×`** lower error), and **`21/24`** on `selectivity`, while `log_simple_leaky_ac` has slightly higher *mean* `selectivity` (`0.99815` vs `0.99677`), `basis_f1` (`0.99866` vs `0.99462`, `3/0/21`), and `euler_4d_hard_auroc` (`1.0000` vs `0.9942`, `2/0/22`) because its zero-threshold linear update activates marginal `p = 53` when `0 < net_cv < 0.087` at the cost of persistent background leakage.
  - `log_dirichlet_clr` vs `log_rational_pade` (`K/(2+K)`): Nearly identical performance (`ap_purity` `0.9989108` vs `0.9989107`, `18/6` CLR wins; identical `basis_f1 = 0.994624`; `zeta_rel_err` `0.001180` vs `0.001143`, `21/3` CLR wins), confirming that the shared $2/r$ critical-threshold bifurcation class drives cavity selectivity.
  - `log_simple_leaky_pos` (G3) & `online_log_simple_pos` (G4): Achieve `1.0000` on `euler_4d_smooth_auroc` and `euler_4d_hard_auroc` despite poor prime-basis isolation (`ap_purity = 0.827 / 0.840`, `basis_f1 = 0.914 / 0.931`, `zeta_rel_err = 0.0393` — **`33×`** worse than CLR), because retaining all `16` primes alongside leaked composites/defects still generates echoes on smooth composites while leaving primes silent.

---

### 5. Mandatory Non-Blocking Interpretive Guardrails (`0 P0 / 0 P1 / 6 P2`)

1. **`P2-1` (Gate-2 `PARTIAL` reporting & root-cause accuracy):** Report `R-J7` strictly as **`PARTIAL` (`3/4` gates, `42/44` literal checks, `14/14` primary Holm tests)** — never substitute `median(log_prime_auroc) = 1.0000` or `median(log_factor_acc) = 1.0000` for the missed pre-registered mean floors (`0.8170 < 0.88`, `0.6563 < 0.72`). Attribute `8/9` Gate-2 tail worlds to premature washboard ramp-on at `t = 13.0` (`6/24` `+1`-trough Frenkel–Kontorova phase slips + `2/24` `+0.5` saddle-ridge stalls) and `1/9` to a Stage-1 split-chain defect (`1400123`), NOT single ejected boundary vertices (`1400115`, `1400120` both scored `1.0000 / 1.0000`).
2. **`P2-2` (Finite-$D_{\max}$ smoothness horizon & convergent half-plane scope):** Preserve [`PROTOCOL.md`](PROTOCOL.md) §1 explicitly: all Euler-product and Dirichlet wave results hold for finite resonator bases $p \le D_{\max}$ in the convergent half-planes ($\sigma = 2$, $\sigma_e = 1.55 > 1$), with honest chance-level collapse (`0.4622`) on `>53`-rough composites (`[3481..4999]`, $\mathrm{spf} \ge 59$). Make zero claims regarding PNT, analytic continuation to $\mathrm{Re}(s) = 1/2$, or nontrivial zeros of $\zeta(s)$.
3. **`P2-3` (Gate-3/4 rival nuance — purity & $\zeta_{\le 53}$ fidelity vs Euler AUROC):** Do not over-claim CLR superiority on Gate-3 `basis_f1` or raw Euler AUROC against `log_simple_leaky_ac` (`basis_f1 = 0.9987` vs `0.9946`) or `log_simple_leaky_pos` (`euler_4d_hard = 1.0000` despite `zeta_rel_err = 0.0393`). Explicitly pair Euler AUROC with prime-basis selectivity (`ap_purity`, `basis_f1`) and $\zeta_{\le 53}$ wave fidelity (`zeta_rel_err`: CLR `0.00118` vs `simple_ac` `0.00995` [`8.4×`] vs `simple_pos` `0.03932` [`33×`]), and acknowledge `log_rational_pade` parity within the shared $2/r$ critical-threshold class.
4. **`P2-4` (Fixed-field Lyapunov ascent vs non-gradient multi-bounce flow):** Keep the Lean `MonotoneOn` free-capital ascent theorem (`closed_loop_two_family_wave_crystal_autonomous_ascent`) scoped strictly to the 8-sector Wave–Crystal ODE and fixed-field shifted-CLR. Characterize the coupled multi-bounce Dirichlet cavity ($\mathcal{E}_K = \Psi_K^2 / (1 - \Psi_K)$) accurately as a contractive ($|\Psi_K| \le 0.581 < 1$), $\mathcal{O}(dt^2)$ RK2-convergent **non-gradient** dissipative feedback flow (audited in Gate 1).
5. **`P2-5` (Exact scope of "zero division" in Door 2):** Clearly distinguish physical subharmonic standing-wave cavity excitation (`2*pi * p_act / L_a` inside `evolve_log_dirichlet_cavity` during resonator settling) from (i) **zero pairwise inter-resonator division (`L_b / L_a`)** in the permutation-invariant logarithmic multi-bounce feedback and (ii) **zero pairwise test-pulse trial division (`X_test / L_a`)** in the collective 4-digit Euler-product sieve (`eval_unordered_euler_readout`) and Gate-2 $\chi^{(2)}$ sieve (`eval_log_dirichlet_chi2_sieve`).
6. **`P2-6` (Tomlinson monomodal premise gap for `R-J8` follow-up):** Note that `tomlinson_monomodal_origin_uniqueness` ($\kappa_0 > A k_w^2$) holds only on the pre-ramp window $t \in [0, 13.0]$ (`A = 0`); once `ramp_sw` reaches `1`, $A k_w^2 / \kappa_0 \approx 3.8 \times 10^4$, explaining why premature ramp-on locks un-relaxed Stage-1 warps into `+1` traps. Extending pre-ramp un-warping (or gating washboard ramp-on on autonomous projective-warp decay) is the direct physics-native fix for Gate 2.
