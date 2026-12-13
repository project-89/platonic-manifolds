# Cold Adversarial Formal-Methods Referee Report — Lean 4 `Edge 23` (`ZeroNNFiberGaugeFluencyLaws.lean`)

**Date:** 2026-12-09  
**Worktree / Branch:** `wt-foundation-bci-k6` (`exp/lean-bci-k6-asymmetric-bridge`)  
**Committed SHA:** `6c63658f8799e59045b1edd50bb4c825d06408c8`  
**Target Files:**
- `Foundation/Rung0_Substrate/ZeroNNFiberGaugeFluencyLaws.lean` (1,466 lines)
- `Foundation.lean` (line 536 import)

---

## Round 1 — Initial Cold Audit Report

**Verdict:** `APPROVED WITH MINOR REVISIONS` (`0` P0 · `5` P1 · `4` P2)

### Independent Verification Run (Round 1)
- `cd foundation && lake env lean ../wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNFiberGaugeFluencyLaws.lean` -> exit code `0`, `0` errors, `0` warnings.
- `#print axioms` on all 4 headline theorems (`Edges 23a–23d`): strictly `[propext, Classical.choice, Quot.sound]` (subset of `AXIOM_ALLOWLIST.txt`).
- Zero `sorry`, zero `admit`, zero custom `axiom`, zero local path leaks, zero dead definitions/lemmas (`18` `def`s and `29` `private lemma`s all live).

### Round 1 Findings
- **`P0` (Blocking Defects):** *None found.* Soundness, edge cases (empty fibers, negative energies, argmax ties, `V = 1`, non-surjective `π`), global variational optimality on the open positive simplex, `H(q)` vs. `H(p)` distinction, `HARD BOUNDARY` compliance, and non-duplication with `ContinuousLanguageConservationAndEquivarianceLaws.lean` & `ZeroNNAsymmetricBrainLanguageLaws.lean` all passed cleanly.
- **`P1-1`:** `Edge 23c` Part 3 proved but did not export `finiteKL (fiberGaugeDist π p E 0) p = 0`, `∀ b ≥ 0, f b < fiberKLMax`, `Tendsto f atTop (nhds (fiberKLMax π p E))`, and `0 < κ → 0 < βs`; Part 4 required `0 < βs` instead of `0 ≤ βs`.
- **`P1-2`:** `Edge 23d` docstring & `HARD BOUNDARY` should explicitly distinguish fixed step-indexed expected per-step cross-entropy from realized sampled-trajectory NLL / `E[exp(NLL)]` and autoregressive prefix drift changing `H(q_t)`; strengthen by adding a direct `fiberGaugeDist` specialization.
- **`P1-3`:** `Edge 23b` omitted `0 ≤ withinFiberKL π q p`, `fiberSkeletonKL π q p ≤ finiteKL q p`, and `withinFiberKL π q p ≤ finiteKL q p`.
- **`P1-4`:** Public `def fiberCondProb` was unmasked off-fiber (`π v ≠ r`).
- **`P1-5`:** `Edge 23a` omitted full `ℝ^R` vertical gauge-shift invariance `E ↦ E + c ∘ π` (and general constant-fiber pointwise identity).
- **`P2-1`:** `NodeMeta` records were inside `noncomputable section`.
- **`P2-2`:** `StrictMono (fiberTotalMean π p E)` was proved internally in `Edge 23a` but not exported.
- **`P2-3`:** 35-line proof duplication of the KL chain rule in `Edge 23b`.
- **`P2-4`:** `NodeMeta` title for `Edge 23c` should explicitly note positive-simplex scope.

---

## Round 2 — Final Cold Audit Sign-Off (Post-Remediation)

**Target Module (Re-audited in full, lines 1–1466):**
- `Foundation/Rung0_Substrate/ZeroNNFiberGaugeFluencyLaws.lean`

**Independent Round-2 Verification Run:**
- `cd foundation && lake env lean ../wt-foundation-bci-k6/Foundation/Rung0_Substrate/ZeroNNFiberGaugeFluencyLaws.lean` -> exit code `0`, `0` errors, `0` warnings.
- `#print axioms` on all 4 headline theorems (`Edges 23a–23d`): strictly `[propext, Classical.choice, Quot.sound]`.
- Zero `sorry`, zero `admit`, zero custom `axiom`, zero local filesystem path leaks.

### Round-2 Verdict: `APPROVED`

**Remaining defects:** `0` P0 · `0` P1 · `0` P2.

### Remediation Audit Checklist

| Item | Status | Verification Notes |
|---|---|---|
| **`P1-1`** (`Edge 23c` ceiling/limit/boundary exports & `0 ≤ βs`) | **VERIFIED FIXED** | `L1118` exports `finiteKL (fiberGaugeDist π p E 0) p = 0`; `L1124–1125` export `∀ b ≥ 0, f b < fiberKLMax` and `Tendsto f atTop (nhds (fiberKLMax π p E))`; `L1127` exports `(0 < κ → 0 < βs)` inside `∃!` without weakening uniqueness (`L1192–1193`); `L1128` relaxes Part 4 to `0 ≤ βs` with an airtight `βs = 0` branch (`L1256–1265`) forcing `q = p = q_0`. |
| **`P1-2`** (`Edge 23d` scope precision & `fiberGaugeDist` specialization) | **VERIFIED FIXED** | Header (`L61–69`), `HARD BOUNDARY` (`L76–82`), theorem docstring (`L1307–1322`), and `NodeMeta` (`L1451–1455`) explicitly separate fixed step-indexed expected per-step CE from realized sampled-trajectory NLL / `E[exp(NLL)]` (noting opposite Jensen direction) and autoregressive prefix drift / `H(q_t)` dependence (including `H(q_t) > H(p_t)`). `L1338–1345` adds a clean, non-vacuous 5th conjunct specializing directly to `fiberGaugeDist π (p t) (Es t) (βs t)`. |
| **`P1-3` & `P2-3`** (`Edge 23b` `0 ≤ withinFiberKL`, bounds & dedup) | **VERIFIED FIXED** | Factored `private lemma fiberKL_chain_rule` (`L638–671`), reducing `hgauge_kl` (`L787–790`) to 3 lines. `L686–689` export `0 ≤ fiberSkeletonKL`, `0 ≤ withinFiberKL` (`L699–718`), `fiberSkeletonKL ≤ finiteKL`, and `withinFiberKL ≤ finiteKL`. |
| **`P1-4`** (`fiberCondProb` off-fiber mask) | **VERIFIED FIXED** | `L118–120` masks `fiberCondProb` with `if π v = r then p v * Real.exp (β * E v) / fiberZ π p E β r else 0` (genuine conditional PMF on all of `Fin V`), and `fiberCondProb_pos` (`L235–241`) takes `hv : v ∈ fiberSet π r`. |
| **`P1-5` & `P2-2`** (`Edge 23a` vertical gauge shift, constant-fiber identity & `StrictMono`) | **VERIFIED FIXED** | `L553` exports full `ℝ^R` vertical gauge-shift invariance `∀ c : Fin R → ℝ, fiberGaugeDist π p (fun v => E v + c (π v)) β = fiberGaugeDist π p E β`; `L554` upgrades frozen-fiber identity to arbitrary constant fibers `∀ u ∈ fiberSet π (π v), E u = E v → q v = p v`; `L561` exports full `StrictMono (fiberTotalMean π p E)`. |
| **`P2-1` & `P2-4`** (computable `NodeMeta` & tightened titles) | **VERIFIED FIXED** | `noncomputable section` (`L96`) closed via `end` at `L1427` before `section RegisteredNodes` (`L1431`), making all 4 `NodeMeta` definitions computable; titles (`L1433–1455`) reflect positive-simplex, vertical-gauge, and expected-CE scope. |

### Final Theorem Status (`Edges 23a–23d`)

| Theorem | Compilation & Axioms | Non-Vacuity & Edge Cases | Docstring / `HARD BOUNDARY` / `NodeMeta` Alignment | Status |
|---|---|---|---|---|
| **`Edge 23a`** (`multi_fiber_gauge_conservation_and_pointwise_frozen_identity`, `L548`) | PASS (`[propext, Classical.choice, Quot.sound]`) | PASS | PASS | **APPROVED** |
| **`Edge 23b`** (`pythagorean_multi_fiber_kl_chain_rule_and_zero_skeleton_tax`, `L682`) | PASS (`[propext, Classical.choice, Quot.sound]`) | PASS | PASS | **APPROVED** |
| **`Edge 23c`** (`legendre_kl_budgeted_fiber_gauge_existence_uniqueness_optimality_and_ppl_ceiling`, `L1109`) | PASS (`[propext, Classical.choice, Quot.sound]`) | PASS | PASS | **APPROVED** |
| **`Edge 23d`** (`autoregressive_sequence_kl_budget_perplexity_ceiling`, `L1323`) | PASS (`[propext, Classical.choice, Quot.sound]`) | PASS | PASS | **APPROVED** |
