# Cold Adversarial Lean 4 Formal-Methods Audit — R2 Verification (`ZeroNNBCISpeechAndCouplingLaws.lean`)

**Date:** `2026-12-04`  
**Branch / Worktree:** `exp/lean-bci-speech-coupling-k3` (`wt-foundation-bci-k3`, isolated off `foundation/main @ 1bfae641b`)  
**Re-Audited Artifacts (disk-verified):**
- `Foundation/Rung0_Substrate/ZeroNNBCISpeechAndCouplingLaws.lean` (`1,228` lines, `16` theorems: Edges `7a–7d`, `8a–8d`, `9a–9c`, `10a–10c`, `11a–11b`)
- `Foundation.lean` (`+1` import at `L500`), compiled `.lake/build/lib/lean/Foundation.olean` & `ZeroNNBCISpeechAndCouplingLaws.olean`
- `k3_lean_build_r2.log` (`50` lines)
- `generated/registry.yaml` (`node_count: 2951 -> 2967`, `+16` entries)

---

## Strict R2 Verdict: **`PASS`** (`0` P0 · `0` P1 · `0` P2)

Every single R1 finding (**5/5 P1s and 3/3 P2s**) is genuinely closed directly on disk, with zero newly introduced regressions, zero warnings, zero `sorry`, zero off-allowlist axioms, zero path leaks, and exact 1-to-1 parity between Lean type signatures, docstrings, `NodeMeta` records, and `generated/registry.yaml`.

---

## R1 Closure Ledger (Disk-Verified)

| R1 Finding | Disk Verification | Status |
|---|---|---|
| **P1-1 (`8c` `C^∞` claim)** | `L446` & `L460–468` explicitly prove `ContDiff ℝ ⊤ (smoothSnrGate mid half kSlope)` via `contDiff_id`, `contDiff_const`, `ContDiff.div`, `ContDiff.neg`, `ContDiff.exp`, and `ContDiff.inv`. `L1141` `NodeMeta.title` and `registry.yaml` match verbatim. | **CLOSED** |
| **P1-2 (`10c` `> 0` claim)** | `L862–863` & `L946–951` explicitly prove `(0 < β → (∃ t : Fin T, r t ≠ 0) → 0 < circExcess hT (fun t => α • μ + β • r t) (fun t => μ + r t))` via `Finset.sum_pos'`. `L1190` `NodeMeta.title` and `registry.yaml` match verbatim. | **CLOSED** |
| **P1-3 (`7b` calibration identifiability)** | `L156–194` adds `(Z_cal_pinv : Matrix (Fin k) (Fin T) ℝ)` and `(hZcal : Z_cal_pinv * Z_cal = 1)`, proving both existence (`∃ W_AB`) and universal recovery (`∀ W_AB, (Z_cal * A_B) * W_AB = Z_cal * A_A → A_B * W_AB = A_A ∧ ((Z_test * A_B) * W_AB) * W_lang = (Z_test * A_A) * W_lang`). Non-vacuous for `k ≤ T, k ≤ dB`. | **CLOSED** |
| **P1-4 & P2-3 (scope caveats, naming, paths)** | `L36` fixed (`specificityGrounding`), `L59/L666–667` fixed (`smoothSnrGate` vs 6-factor `g_speak`), `L335` fixed (`living_mind/thought_n2.py`), temporary worktree names completely removed (`0` grep hits), and explicit `Honest scope caveats` added to Edges 7 (`L119–126`), 8 (`L283–292`), 9 (`L576–582`), 10 (`L691–697`), and 11 (`L957–964`). | **CLOSED** |
| **P2-1 (`8d` sharpness)** | `L544–570` proves all 5 conjuncts: `x ≤ 0 → clip01 x = 0`, `x < 0 → HasDerivAt clip01 0 x`, `1 ≤ x → clip01 x = 1`, `1 < x → HasDerivAt clip01 0 x`, and strict `smoothSnrGate` separation. | **CLOSED** |
| **P2-2 (`8b`, `9b`, `7d` polish)** | `8b` (`L391`) adds explicit `∀ i, h' i - meanScore h' = h i - meanScore h`; `9b` (`L645, L652`) adds `hτ : τ < T` and explicit nonemptiness witness `∃ t : Fin T, τ ≤ t.val`; `7d` (`L239`) aligns docstring to universal `u, v ∈ E`. | **CLOSED** |
| **P1-5 (full root build & `gen_views`)** | `k3_lean_build_r2.log` builds `ZeroNNBCISpeechAndCouplingLaws` (`0` warnings, `0` errors, `16/16` `#print axioms` strictly `[propext, Classical.choice, Quot.sound]`). Both `ZeroNNBCISpeechAndCouplingLaws.olean` and root `Foundation.olean` exist on disk with fresh post-edit timestamps. `git diff generated/registry.yaml` cleanly advances `node_count: 2951 -> 2967` with strictly the 16 new `proven` `rung: 0` nodes (`sorry: false`, `axiom_basis: [propext, Classical.choice, Quot.sound]`, `9` `mathematics` + `7` `controller`). | **CLOSED** |
| **Hygiene & zero regressions** | `0` local machine paths, `0` `sorry`/`admit`/custom axioms, `git status --short` shows strictly `M Foundation.lean`, `M generated/registry.yaml`, `?? Foundation/Rung0_Substrate/ZeroNNBCISpeechAndCouplingLaws.lean`. | **PASS** |

---

## Non-Blocking Merge-CI Note
- Before running full `ci/check.sh` (Gate 7) on merge to `main`, run `./foundationctl render` and `experiments/lm_core/render_status.py` if any companion rendered views (`generated/program_status.md`, `generated/living_mind_inventory.json`) track `node_count` or `Foundation.lean` digests. Nothing in the Lean 4 formalization itself requires any further edits.
