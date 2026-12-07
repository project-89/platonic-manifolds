# Round-3 audit: `zero_nn_eeg_manifold` v3

**Verdict: PASS WITH MINOR CAVEATS (conditional).** No P0 remains. Five P1 fixes are required before the ledger or the Lean docstrings are cited outside the repo. All five are wording or labeling changes; none needs a new experiment.

This check was static only. I had no shell, so I did not rebuild the Lean file, recompute the SHA256, run the gate script or run the tests. The Write tool was also disabled, so no plan file was saved and this message is the whole report. I deliberately did not read the existing `audits/OPUS55_ADVERSARIAL_AUDIT_ROUND3_2026-12-03.md`, so this report is independent of it.

## 1. Round-2 closure

| Item | Status | Evidence |
|---|---|---|
| Opus P0-A (warm-start / reconnect bypasses the lock) | **Closed** | `muse_engine.py:1337-1362` sets `manifold_locked=False`, zeroes the `lopo_*` counters and clears the stale `rest_*` state. `connect()` resets state at `:568-575`. Test at `test_muse_engine_invariants.py:69-92`. |
| Opus P0-B (Lean build can't be reproduced) | **Closed, with a P1 caveat** | The script and receipt now exist. `verify_receipts_and_invariants.py:25-70` checks the SHA, that every theorem has its own axiom print, and that each axiom list stays inside the allowlist. Caveat: the receipt was built at foundation `72740286…`, but AGENTS.md:102 pins `e84238aae`, git shows `M foundation`, and the Mathlib version isn't recorded (P1-5). |
| Neon `dur_go` duration confound | **Headline closed; 2×2 interpretation still open** | Disclosed at JSON `:494-499`. The 180-bin prefix is truly the same length for every trial (`run_pilot_f3c…py:430-432`), but see P1-3 and P2-1. |
| D3E reporting | **Closed** | FINDINGS `:57-76` reports all 6 partials, the multiplicity caveat and the BOS bug. Lean 3g's docstring now contradicts it (P1-2). |
| F3c QA2 retraction | **Closed** | FINDINGS `:17`, `:116`; JSON balanced QA2 = 56%, p = 0.136. |
| `muse_studio` test isolation | **Closed, minor inaccuracy** | Both stateful tests use a temp directory and restore `SESSIONS_DIR`. But importing the engine runs `SESSIONS_DIR.mkdir` (`muse_engine.py:76-77`) before the override, and `test_m11` has no temp directory. So the "from line 1" claim at `:5` is slightly false, though nothing gets written. |

## 2. The 15 new v3 theorems

All 15 proofs are sound as written. No hypothesis is vacuous, contradictory or a restatement of the conclusion. For example, 2g's hypotheses are all met by uniform ±1 random coordinates with a global sign flip and κ = 1. The problems are about how faithfully the theorems model the code and data, and how they are framed.

### 1f–1h: Riemannian whitening and the Berger surge

**1f genuinely generalizes 1d.**
- `Q = WA` is orthogonal, the functional calculus commutes with conjugation by Q, and log-SPD distances are preserved.
- It requires a square, invertible `A`, so it covers sensor-level gain or mixing changes between sessions. It cannot coexist with 1e's lead field, which has fewer channels than sources.
- The hypothesis `W(AAᵀ)Wᵀ = 1` quietly sets the rest source covariance to the identity. That is harmless after reparametrizing, but should be stated.
- It proves that *distances* are preserved. The engine's decoder uses log-SPD *coordinates* and fixed prototypes, and those rotate by an unknown `Q` between sessions. Warm-starting from a 3-month-old session is exactly that case, so 1f gives no guarantee there.

**1g is correct.** It gets the spectrum {1, 1+γ}, the exact matrix log `log(1+γ)·uuᵀ`, and the Frobenius norm `log(1+γ)²`. But the "obstruction" is close to definitional: if `M ≠ I` then `log M ≠ 0`. It is not formally linked to 1f.

**1h is correct projector algebra, with gaps:**
- It needs the exact alpha direction `u`, and has no error bound when `u` is estimated.
- It erases any task signal along `u`.
- The deflated matrix is singular. Protocol rule 1 (`FAILURE_EDGES:74`) then takes its matrix log, which only works through Mathlib's convention that `log 0 = 0`. The pipeline needs to restrict to the subspace orthogonal to `u`.

### 1i–1k: CLR collapse vs the class-share guard (these do not model `muse_engine.py`)

**1i and 1j are valid on their own terms.** In 1j the induction is genuine: "predict `c*` forever" is derived, not assumed. But:
- The Lean update rules (Lean `:480-486`) decay **every** class each step. The engine decays **only the predicted class** (`muse_engine.py:1864-1866`).
- The engine decides with `runner_up_contrast_scores` against a live observation, after a learned rotation. The Lean model takes the argmax of a projection onto a constant drift vector.
- So "exponential decay of competitors" is an artifact of the model, and the absorbing-basin result reduces to "a constant input gives a constant argmax".

**1k's claim that it "directly formalizes" the engine guard is false** (Lean `:663`, FAILURE_EDGES `:29`, including the "0.45825 in `muse_engine.py`" figure):
- The engine starts its weights at zero, not on the probability simplex (`:1345`).
- It skips the guard for the first 6 updates (`:1861`), so one class's share can reach 1.0.
- It adds `w_b = 0.45·r_t·c12`, which lies between 0.081 and 0.45, rather than α = 0.015 (`:1863`).
- Worked example: starting from total weight 1 and share 0.44, a guarded step with `w_b = 0.45` gives share ≈ 0.61, well above 0.45825.
- 1k only caps the weight shares. It does not prevent 1j-style capture of the *decision*. Under steady drift the engine's guard just freezes learning, while the captured class's prototype keeps the drift it already absorbed.

### 2e–2g: the anti-concentration lower bound

- **2e (Paley–Zygmund), 2f (fourth-moment bound) and 2g** are correct. 2g chains them properly: E[S²] = d·v, apply Paley–Zygmund to S², use the tail bound, then halve by symmetry.
- **With 2b, this gives a genuine two-sided threshold at Δ² ≈ √(d·v), but only where both sets of hypotheses hold.** 2b assumes variance at most v; 2g assumes variance exactly v plus fourth-moment, 4-wise and symmetry conditions.
- Small nit: the docstring says θ < 1, but the code allows θ ≤ 1.
- Connecting this to the F1b failure is still a mechanism, not an explanation: d_η, v and Δ were never measured on the fMRI features.

### 3e–3g: the Goldilocks corridor

- **3e (RMSNorm ignores positive rescaling) is exact.** Because RMSNorm acts per token, it holds for the first sublayer under **both** `all_tokens` and `patch_only` scaling. So the ledger's caveat (`FAILURE_EDGES:47`, "`patch_only` remains future work") points at the wrong gap. The real gaps are the MLP sublayer, propagation through later layers, and RMSNorm's ε term, which breaks the invariance as λ → 0.
- **3f is correct** (3a applied in both directions).
- **3g is a correct necessary condition, but its constants are never measured:** the write-to-stream norm ratio ‖w‖/‖h‖ and the two thresholds.
- **"Directly explains D3E Exp A collapsing in both directions" (Lean `:1511-1512`) and "directly fixes" (`FAILURE_EDGES:46`) overclaim:**
  - FINDINGS `:57` itself says a single-factor norm explanation is falsified (shrinking λ at L = 18 / 12 does not rescue performance).
  - Llama at L8 keeps 86.9% readout at 0.25×, which contradicts reading small λ as "the context gets overwritten".
  - So 3e–3g make the theory *consistent with* D3E; they do not resolve it.

### 5c–5d: the √(log |V|) hubness ceiling

- **Both are correct.** But 5c assumes the distractor words' margins are independent. Real distractor margins share the same noise and the same true-word term, so they are positively correlated.
- **The "contrast with 5a" compares different tasks.**
  - 5a is a yes/no detection after averaging K segments.
  - 5d is picking one word out of M from a single slot.
  - An argmax over K-averaged scores also gains the √K factor; its failure threshold becomes K·μ²/σ² ≲ log M.
  - So the result supports "a single-slot argmax is limited by log |V|", not "continuous beats discrete" (Lean `:1796-1797`, `FAILURE_EDGES:61`).

### 6c: full z-score variance shrinkage

- **Correct, but narrower than claimed:**
  - The mixture variance is a *definition*; the "law of total variance" is never derived.
  - It only covers a calibration prior of exactly 1/2 moving to an evaluation prior below 1/2.
- **It runs the opposite way to the F3c data.** The leaks happen when training on Block 6 (prior 0.70) and evaluating on Block 5 (prior 0.475).
  - Moving toward 1/2, the mixture variance *grows* (from 0.21 to 0.249, in units of (μ₊−μ₋)²).
  - That growth weakens the threshold breach. 6b's mean shift is what drives it.
- F3c also z-scores each input feature, not a single output score.
- So `FAILURE_EDGES:68` presenting 6c as an explanation of Step 4 is wrong.

### Build, receipt and tier framing

- **The receipt looks clean:**
  - 35 theorems, each with its own axiom print, and every axiom list within {propext, Classical.choice, Quot.sound}.
  - 0 warnings, 0 errors, exit code 0.
  - The source has no `axiom`, `sorry` or `admit`, and file timestamps show the receipt is newer than the `.lean` file.
- The shell script's "allowed axioms only" line just searches for `sorryAx` (`verify_lean_edges.sh:39,54`). The Python gate makes up for this by actually parsing each axiom list (`:51-66`).
- The file imports only Mathlib. So the build depends on Foundation's toolchain and Mathlib version, and that Mathlib version isn't recorded. It matters because names like `Unitary.conjStarAlgAut` and `div_lt_div_of_pos_left` change between Mathlib versions.
- **The Lean companion declares no evidence tier.** Saying it isn't claimed `PROVEN` until migrated into `foundation/` is honest, but AGENTS.md §4 requires every claim to carry one of the six tiers.

## 3. Remaining issues

**P1: required wording and label fixes**
1. **1k and 1i/1j vs the engine.** Either reword 1k as an "idealized share-capped update, not the engine", or change the engine to match: decay all classes, add α, start the weights on the simplex, drop the 6-update warm-up, and add a test that asserts the share cap. Add the same note to 1i/1j about all-class vs predicted-class decay.
2. **The 3g, 5d and 6c "explains" claims** (Lean `:1511`, `:1796`, `:1904-1913`; FAILURE_EDGES `:46`, `:61`, `:68`). Downgrade them to "consistent mechanism, constants not measured". For 6c, state that its direction is the opposite of the actual 0.70 → 0.475 shift.
3. **The full-epoch 2×2 firewall rows still carry trial duration** (JSON `:500-591`, `:638`; FINDINGS `:18`, `:121-125`).
   - Dropping `log1p(T)` does not remove duration: an 8-bin descriptor over variable-length windows still encodes T.
   - The numbers show it: AUROC 0.997–1.0 for the full-epoch rows, 0.771 for the duration-free prefix, and 0.994 from duration alone.
   - The reading "balanced prior drove leaks 21 → 7 → 4" needs that caveat.
4. **Evidence tiers are inflated.** AGENTS.md §4 requires pre-registered endpoints for `MEASURED (Audited)`. Either label these `PRELIMINARY / EXPLORATORY`, or put "post-audit re-run, not pre-registered" inside the tier cell. Affected rows:
   - F3c Steps 1–4 (FINDINGS `:28-29`) are post-audit re-runs on the same test data:
     - the online cadence was tuned after Round 1;
     - the 180-bin cutoff was chosen from the shortest private trial (189), computed over all labels;
     - Step 4 is only 80 trials, same day, 2 folds.
   - F4c (`:27`) reuses the holdout stories already inspected in Round 1.
5. **Pin the receipt's environment.** Either commit the root `foundation` pointer at `72740286…` (and update AGENTS.md / PROGRAM_MAP), or rebuild at the pinned commit. Also record the Mathlib version from `lake-manifest.json` in the receipt.

**P2: smaller fixes**
1. The JSON key `strictly_duration_free_causal_prefix_300bins_6p0s` (`:615`; script `:526`) is mislabeled. Private trials as short as 189 bins are cut below 300, so window length differs by class. FINDINGS already calls it "partial-duration"; rename the key to match.
2. The gate's F3c check (`verify_receipts_and_invariants.py:100-106`) prints the duration-confounded legacy row (`…theorem6b_fix`) as the firewall headline and checks nothing about the duration-free row. Make it check the 180-bin row.
3. Correct the test docstring's "isolated from line 1" claim, or move the `mkdir` out of import time.
4. 1h followed by a matrix log is ill-defined on the singular deflated matrix. Restrict to the subspace orthogonal to `u` and add an error bound for an estimated `u`.
5. In 1f, state that `A` is square and rest is normalized to the identity, and that decoders working in coordinates across sessions (warm-start) are not covered.
6. In 3e–3f, note that RMSNorm's ε breaks the invariance at small λ, and that propagation through the MLP and later layers is unproven.
7. Make 2g's docstring match the code (θ ≤ 1).
8. Give the Lean companion an explicit evidence tier.
