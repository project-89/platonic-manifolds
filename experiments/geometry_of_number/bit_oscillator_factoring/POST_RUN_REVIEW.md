# Experiment `R-J25` Post-Run Review — Compact `O(log M)` Carry-Coupled Bit-Oscillator Multiplication on Living `Foundation.CLR` + `R-J23` Reset

*Evidence Tiers: `PROVEN (Lean 4)` (formal algebraic, well-geometry, Lyapunov & clause-starvation theorems) + `MEASURED (Audited)` (sealed 32-world confirmatory run, cold-certified **`AUDIT PASSED WITH GUARDRAILS`**, `0 P0 / 0 P1 / 4 P2`).*

---

## The Story Emerging from the Data

**1. What was the hypothesis we were testing?**
Our previous experiment (`R-J24`) tried factoring compactly by searching for smooth prime-base building blocks, and ran straight into a mathematical cliff where smooth combinations vanish as numbers grow. Here we tested a completely different physical design with zero prime-base smoothness sieve: a compact network of living coupled oscillators wired directly as a grade-school binary multiplication table, with one oscillator for each unknown factor bit and one carry oscillator linking each column to the next. We asked four questions: (a) Can this compact smoothness-free oscillator circuit factor real balanced semiprimes end-to-end, and does nudging carries toward whole numbers beat letting them float as continuous fractions? (b) Does letting the coupling stiffnesses adjust on their own beat keeping them frozen at a fixed equilibrium value? (c) Does plain self-adjustment fall into a predicted trap where chronically violated multiplication columns starve their own coupling strength — and can uniform equilibrium resets partially rescue it while a dual-sign clause-memory rule eliminates it? (d) As bit length grows, do both continuous oscillators and a matched instant-carry discrete search baseline still run into a steep exponential difficulty wall?

**2. Did it pass, fail, or come back mixed?**
It came back **honestly mixed — three of four gates passed (`10/11` checks, `5/5` exact invariants), with one genuinely informative sub-test failure preserved verbatim**. Every single held-out semiprime across the entire solvable band was factored end-to-end without any prime-base sieve, living self-adjustment beat the frozen-stiffness baseline cleanly and significantly, the predicted column-starvation trap appeared unanimously across every hard problem and responded to both uniform resets and dual-sign clause memory exactly as theorized, and the exponential scaling barrier appeared cleanly across both continuous oscillators and discrete search. Only one pre-registered sub-check missed its statistical bar: gently nudging carry oscillators toward whole numbers improved the typical solve rate across every size rung, yet did not achieve statistical significance across all worlds because free-floating carries actually outperformed whole-number carries on about a third of the problems.

**3. Mechanically, *why* did it behave that way?**
The single missed check uncovered a subtle and genuinely useful piece of living-lattice mechanics. Letting carries slide freely as continuous fractions cuts two ways. On sparse multiplications with small carries, fractional carries let parity mistakes leak sideways across columns instead of forcing the bit oscillators to snap cleanly onto the true factors, so whole-number carry locking usually wins. On dense multiplications with large carries, however, whole-number carry potentials act like speed bumps that slow carries down while they try to climb to larger values — and while a column sits temporarily out of balance, standard self-adjustment starts starving that column's coupling strength. Removing the carry barriers lets fractional carries absorb part of that imbalance, shielding column couplings from starvation and making dense worlds easier to slide across. Meanwhile, uniform equilibrium resets rescue starved columns only partway because refreshing every bond at once also temporarily re-stiffens the bit and carry ridges that oscillators need to cross; keeping ridge-melting on bits and carries while letting unsatisfied columns push *harder* instead of giving up avoids both traps and nearly doubles solve rate over frozen stiffness. Yet even with dual-sign clause memory, the underlying binary-multiplication energy surface remains a rugged spin glass full of competing local traps, so solve probability still decays exponentially with bit length — a real constant-factor win without flattening the exponential wall.

**4. What does this tell us to try next?**
First, keep this honest mixed scorecard locked without moving goalposts: the living-over-frozen advantage, the clause-starvation mechanism, and the exponential binary spin-glass barrier are all certified discoveries. Second, if a future test isolates integer carry quantization cleanly without starvation confounding it, it should pair dual-sign clause memory *with* carry locking against dual-sign clause memory *without* carry locking. Third, since both compact smoothness-sieve lattices (`R-J24`) and compact carry-coupled binary multiplication circuits (`R-J25`) run into distinct classical barriers, our next frontier (`R-J26`) moves directly to the third compact family: testing whether a **nonlinear living gauge fold** can localize the hidden Chinese Remainder Theorem product seam on $\mathbb{Z}/M\mathbb{Z} \cong \mathbb{Z}/p\mathbb{Z} \times \mathbb{Z}/q\mathbb{Z}$ before coarse-graining, or whether blind smooth gauge potentials face an exact Archimedean coset-orthogonality screening wall.

---

## Technical Details & Receipts

### Provenance, Commits & Audit Trail

| Artifact | Value / Receipt |
|---|---|
| **Worktree Branch** | `research/faithful-gauge-coherence-capital` |
| **Lean 4 Spine (`PROVEN (Lean 4)`)** | [`../bit_oscillator_factoring_proof/BitOscillatorFactoring.lean`](../bit_oscillator_factoring_proof/BitOscillatorFactoring.lean) (`6/6` declarations, `0 sorry`, `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `Foundation` ancestor `73607b2f2ac580a25e2201ce3f4fbbdd2562142a` with `10/10` upstream SHA-256 checks) |
| **Lean Proof SHA-256** | `96ab47eb422fb3d952c7e11fe60c059f1ab765b63c01d2901603677f8c2cee4d` (`receipt.json`: `fd5cc4300a8f51ac703f4a465599c26b5333b340a51021323a776238de2655a3`) |
| **Pre-Run R1 Cold Audit** | Native read-only `research` subagent (`f71fe351`): `FIX BEFORE PIN` (`1 P0 / 2 P1 / 5 P2`) — fixed Weyl-strided SplitMix64 trajectory stream separation (`min_gap >= 2^48 + 1`), matched `discrete_sa` initial bits & 20-step readout cadence, fail-closed `inv_cpp_vs_python_parity`, scale-balanced log-ratio paired tests for G1/G2, `B = 1024` at `16b`, `-ffp-contract=off` |
| **Pre-Run R2 Cold Audit** | Native read-only `research` subagent (`1fab5846`): **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 2` non-blocking `P2`) |
| **Locked `PIN` Commit** | `d2b5524946fc14afca5ac69fa2a7710231740a2a` (`git_clean = true`, `10`-file `pre_run_bundle_sha256 = 7767fa02449c0c2f12482ee2fd32da083aea40a201b16d2541307f9ab46e4a60`) |
| **Immutable `ARCHIVE` Commit** | `7e56ecc9b5eaeb3f7b6e8fc67bd212b90428eb5e` (`ARCHIVE^ == PIN`, `32` held-out worlds, seeds `2_500_100..2_500_603`, `python3 -B -O`, `635.4s`) |
| **Archived Receipt SHA-256** | `per_world.jsonl`: `afe4dd9769f3765400e5285eee25ebf393d2bc29364101736ef34083198043b4`<br>`summary.json`: `61405c4414a24ca4982ba53b151a2426f023ab3dac96f66aa808e56047cc6fb5` |
| **Deterministic Replay** | `3/3` cross-flag (`-B` vs `-B -O`) bit-exact replays verified (`bit_10b_w00 M=493`, `bit_14b_w00 M=5893`, `bit_20b_w00 M=576833`) + 4-thread `B = 64` C++-vs-Python parity (`max_kcol_end_diff = 4.44e-16`, `max_med_res_diff = 0.0`, `solved_count_match = true`) |
| **Post-Run Certification Audit** | Native read-only `research` subagent (`76d3a552`): **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 4 P2`; `0.0` float diff across every gate, rollup & invariant; `64/64` primes & `192/192` method-world factor checks exact; `32/32` pre-reset causal identity & Lyapunov `max_neg_drop = 0.0`; `0` path leaks) |

---

### Pre-Registered Gate Scorecard (`ARCHIVE = 7e56ecc9`)

**Overall Verdict:** `FAIL` (`3/4` Gates, `10/11` Checks, `5/5` Exact Invariants, `32` Held-Out Worlds)

| Gate / Check | Result | Measured Value | Pre-Registered Threshold |
|---|---|---|---|
| **G1.1** `g1_factor_rate_10b_12b` | **PASS** | `living_reset = 12/12`, `living_mem_dual = 12/12` | `12/12` both |
| **G1.2** `g1_factor_rate_16b` | **PASS** | `living_mem_dual = 6/6` (`living_reset = 6/6`, `frozen_K = 5/6`) | `>= 5/6` |
| **G1.3** `g1_quantized_beats_free_carry` | **FAIL** | `med_ratio = 1.3875`, `15/24` wins, `p_raw = p_holm = 0.1023` | `med_ratio >= 1.25` AND `p_holm < 0.01` |
| **G2.1** `g2_autonomous_bit_softening` | **PASS** | `32/32` (`med_kbit_min_pre = 4.380e-5`, `frozen_K = K* = 1.4743`) | `32/32` `< 0.05 K*` |
| **G2.2** `g2_living_reset_beats_frozen` | **PASS** | `ratio of means = 1.4542x`, `21/24` wins, `p_holm = 1.800e-4` | `>= 1.25x` AND `p_holm < 1e-3` |
| **G2.3** `g2_living_mem_dual_beats_frozen` | **PASS** | `ratio of means = 1.9511x`, `16/24` wins, `p_holm = 3.200e-4` | `>= 1.25x` AND `p_holm < 1e-3` |
| **G3.1** `g3_unreset_clause_starvation` | **PASS** | `14/14` starved, `med_res_l1` ratio `2.3929x` vs `frozen_K`, `p_holm = 1.831e-4` | `14/14`, `>= 1.60x`, `p_holm < 1e-3` |
| **G3.2** `g3_reset_rescues_starvation` | **PASS** | `14/14` lifted `kcol_end`, `med_res_l1` ratio `0.7939x` vs `no_reset`, `p_holm = 1.831e-4` | `14/14`, `<= 0.85x`, `p_holm < 1e-3` |
| **G3.3** `g3_dual_memory_eliminates_starvation` | **PASS** | `14/14` `kcol_end > 1.5 K*`, `med_res_l1` ratio `0.4958x` vs `no_reset`, `p_holm = 1.831e-4` | `14/14`, `<= 0.55x`, `p_holm < 1e-3` |
| **G4.1** `g4_continuous_exponential_collapse` | **PASS** | Slopes `-0.7197` (`reset`) / `-0.7559` (`mem_dual`) log2/bit; `24b = 0.00%` | `<= -0.40` both AND `24b <= 1%` |
| **G4.2** `g4_discrete_sa_overhead_and_collapse` | **PASS** | `16b` SA/mem `= 67.46x` (`40.6%` vs `0.60%`); SA `24b/10b = 0.00586` (`0.59%` vs `99.9%`) | `> 10x` at 16b AND `<= 0.05` ratio |

### Per-Arm Summary (`32` Held-Out Balanced Semiprimes)

| Arm (`bits`, `n_osc`, worlds, `B`) | `frozen_K` solve (`fac`) | `living_no_reset` solve (`fac`) | `living_reset` solve (`fac`) | `living_mem_dual` solve (`fac`) | `free_carry_abl` solve (`fac`) | `discrete_sa` solve (`fac`) | `med \|Δ\|_1` (`no/rst/mem/frz`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bit_10b` (`15` osc, `6` w, `512`) | `7.26%` (`6/6`) | `12.50%` (`6/6`) | `11.07%` (`6/6`) | `16.80%` (`6/6`) | `9.70%` (`6/6`) | `99.93%` (`6/6`) | `3.5 / 3.5 / 3.0 / 3.0` |
| `bit_12b` (`19` osc, `6` w, `512`) | `4.49%` (`6/6`) | `5.11%` (`6/6`) | `5.99%` (`6/6`) | `5.66%` (`6/6`) | `3.65%` (`6/6`) | `76.37%` (`6/6`) | `5.0 / 4.0 / 4.0 / 4.0` |
| `bit_14b` (`23` osc, `6` w, `512`) | `0.81%` (`5/6`) | `1.40%` (`6/6`) | `1.27%` (`6/6`) | `2.25%` (`6/6`) | `1.11%` (`6/6`) | `60.35%` (`6/6`) | `8.0 / 6.0 / 5.0 / 5.0` |
| `bit_16b` (`27` osc, `6` w, `1024`) | `0.41%` (`5/6`) | `0.37%` (`6/6`) | `0.54%` (`6/6`) | `0.60%` (`6/6`) | `0.33%` (`6/6`) | `40.62%` (`6/6`) | `11.0 / 9.0 / 6.75 / 5.5` |
| `bit_20b` (`35` osc, `4` w, `512`) | `0.10%` (`2/4`) | `0.05%` (`1/4`) | `0.10%` (`2/4`) | `0.10%` (`2/4`) | `0.05%` (`1/4`) | `5.76%` (`4/4`) | `20.0 / 15.5 / 9.0 / 8.0` |
| `bit_24b` (`43` osc, `4` w, `512`) | `0.00%` (`0/4`) | `0.00%` (`0/4`) | `0.00%` (`0/4`) | `0.00%` (`0/4`) | `0.00%` (`0/4`) | `0.59%` (`3/4`) | `33.0 / 26.0 / 11.0 / 11.0` |

---

### Mandatory Certification Guardrails (`P2-G1..P2-G4`)

1. **`P2-G1` (Keep `G1.3` Honestly Failed; Do Not Substitute Confounded Contrast):** Under `living_reset` vs `free_carry_abl`, unquantized carries (`carry_w = 0`) achieved higher `kcol_end` on `32/32` worlds and lower `med_res_l1` on `14/14` hard worlds by buffering transient `|\Delta_t|` on high-carry semiprimes (`mean maxC/n = 0.389` on the `8` losses vs `0.285` on the `15` wins). While `living_mem_dual` beats `free_carry_abl` on `18/24` worlds (`mean_ratio = 1.713`, exploratory `p = 2.0e-4`), that comparison confounds carry quantization with the change in `K_col` update law and must NOT replace pre-registered `G1.3`.
2. **`P2-G2` (Epistemic Boundary Between Lean `Foundation.CLR` and Empirical `living_mem_dual`):** `BitOscillatorFactoring.lean` Theorem 4b and `inv_continuous_capital_lyapunov` prove/verify autonomous Free Coherence Capital ascent for standard `Foundation.CLR`. The dual-sign clause-memory update on `K_col` (`living_mem_dual`) is an empirically audited mechanism (`MEASURED (Audited)`), not a Lean-proved Lyapunov ODE.
3. **`P2-G3` (`R-J23` Uniform Reset Is a Partial Starvation Rescue):** `living_reset` significantly cuts hard-world residuals (`0.794x` vs `living_no_reset`, `14/14` worlds) and beats `frozen_K` on solvable solve rate (`1.454x`, `21/24` worlds), yet between resets `CLR` re-starves violated columns (`kcol_end ~ 0.57–0.63`) and uniform resetting re-stiffens bit/carry barriers simultaneously (near-parity with `living_no_reset` on solvable solve rate, `0.973x`). Full starvation elimination requires dual-sign clause memory (`living_mem_dual`).
4. **`P2-G4` (Exponential Spin-Glass Barrier & Minor Numerical/Sampling Disclosures):** All continuous modes share virtually identical exponential decay slopes (`-0.71` to `-0.79` log2-prob/bit on `10b..20b`, `0.00%` at `24b`); living plasticity yields a real `1.45x–1.95x` constant-factor gain in `10b..16b` without flattening the exponential barrier. Minor transparency notes: (a) `frozen_K` `kcol_end` differs from `K*(5)` by at most `1.69e-14` solely from IEEE-754 float64 repeated summation over `B * 2n` terms; (b) `bit_10b` shares `M = 899 = 29 * 31` with `smoke_results` due to the finite `C(5,2) = 10` odd 5-bit balanced semiprime universe disclosed in `PROTOCOL.md` (`0` overlap in seeds, initial states, noise streams, or any `12b..24b` semiprime).
