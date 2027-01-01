# Experiment NA-1: Blind Discovery of Non-Abelian Symmetry & Compositional Generalization on a Living Lattice

## Story Emerging from the Data

### What hypothesis were we testing?
In the real world, order matters: turning an object left and then tipping it forward leaves it in a different orientation than tipping it forward first and turning it left second. Many simple oscillator systems only track flat circular phases, where doing step A then step B always produces the exact same outcome as step B then step A. We wanted to know whether a **purely physical, self-adjusting lattice of geometric rotors** — with zero neural networks, zero training labels, and zero prior knowledge of the hidden rules — could watch incomplete, scrambled snapshots of an order-dependent world, spontaneously crystallize the true hidden rotational symmetries, predict brand-new multi-step combinations it had never witnessed, and automatically weaken misleading, contradictory observations on its own.

### Did it pass, fail, or come back mixed?
It came back **genuinely mixed — a strong honest partial pass**. On the sealed, never-before-seen test suite, the living geometric lattice passed its formal-foundations and dimensional-obstruction test, passed its clean order-dependent composition test, and passed its corrupted-observation self-purification test, dramatically outperforming flat phase lattices, static spectral baselines, and fixed-connection copies of itself. However, on the final test — predicting brand-new cross-combinations across a completely unseen quadrant of two independent symmetry worlds — almost every test world crystallized cleanly and predicted perfectly, while **one single world settled into a mismatched, order-conflicting arrangement**. Under our strict pre-committed scoring rules, that single miss prevented the final statistical gate from passing, so the sealed overall verdict stands honestly as a partial pass.

### Mechanically, why did it behave that way?
Three clean physical mechanisms explain both the wins and the single miss:

1. **Order requires real multi-dimensional rotations, not flat phases.** Flat circular phases always commute, so they structurally collapse the difference between doing A-then-B and B-then-A. Likewise, when a hidden symmetry has a genuine geometric obstruction that cannot fit inside ordinary three-dimensional rotations, trying to force it into three dimensions breaks prediction; giving the lattice one extra geometric dimension lets the exact symmetry snap cleanly into place.
2. **Living connections let the lattice reject lies without being told which observations are lies.** When contradictory, corrupted observations are injected alongside truthful ones, a frozen lattice tries to compromise between the truth and the contradictions, warping its whole geometry and ruining multi-step prediction. In the living lattice, every connection continually adjusts its own strength according to how well it agrees with the collective global geometry. Truthful transitions reinforce one another and strengthen into a rigid crystal, while contradictory observations clash with the global structure and automatically melt away — until corruption crosses the majority threshold, where the lattice honestly breaks down because the contradictory majority overwhelms the truthful minority.
3. **Why one composite world missed.** In the composite two-part worlds, the two independent symmetry families are supposed to act without interfering with each other. In almost every sealed world, the lattice settled into mutually non-interfering rotations and predicted every unseen cross-combination perfectly. In the single failing world, the solver settled into a high-agreement local arrangement where the two families' rotations still clashed with each other, breaking cross-factor generalization. Whether that arises from a glassy local-minimum trap during annealing is an open mechanistic hypothesis to test next.

### What does this tell us to try next?
First, keep this sealed failure intact as permanent evidence — never retune on sealed worlds. Second, use fresh, independently sealed worlds to probe the trajectory dynamics of composite symmetry worlds: test why a cross-factor conflict can survive settling, whether gentler or structured multi-stage annealing eliminates the rare misfolded basin without adding prior labels, and whether the same self-purifying non-Abelian rotor geometry extends cleanly to continuous and higher-dimensional compositional streams.

---

## Technical Details & Receipts

### Epistemic Tiers & Final Verdict

- **Formal Companion (`../nonabelian_symmetry_composition_proof/`):** **`PROVEN (Lean 4)`** — `8/8` public theorems, `0 sorry`, `0 admit`, `-DwarningAsError=true`, axioms strictly $\subseteq$ `[propext, Classical.choice, Quot.sound]` (verified dual-mode `-B -O` and `-B` against `foundation` `b5d0645fa146666262895abf2bdd6e75393bb15d`, Lean `v4.31.0-rc1`).
- **Sealed Confirmatory Suite (`results/nonabelian_symmetry_composition/nonabelian_symmetry_composition/`):** **`MEASURED (Audited)`** — Post-run independent audit disposition **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 3 P2`; [NA-1 Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Aa0d12535-bba9-48a8-a273-e3f5219400ed%3Adelegate-task%3Ana1-postrun-audit-astra)).
- **Sealed Overall Outcome:** **`overall_pass = false`** — **`3/4` gates**, **`22/23` checks**, **`10/12` Holm–Bonferroni tests** (`Gates 1–3 PASS`, `Gate 4 FAIL` on `holm_family3_all_4_pass`).

### Gate-by-Gate Sealed Scorecard (`N = 60` Worlds, Seeds `7,200,100–7,200,573`, `0` DEV Overlap)

| Gate | Checks | Holm Tests | Verdict | Headline Sealed Metrics |
|---|---:|---:|---|---|
| **Gate 1** — Formal Foundations & $Q_8$ Obstruction | 5/5 | — | **PASS** | `8/8` Lean witnesses; gauge invariance (`det = +1` & `det = -1`) `≤ 1.78e-14`; perm equivariance `≤ 3.55e-15` (step) / `≤ 7.11e-15` (full solver); $Q_8$ in $O(3)$ `51.56%` mean 2-hop (`max 58.33%`, `max 4-hop 57.00%`) vs $O(4)$ **`100.00%` min across `4/4` worlds** |
| **Gate 2** — Clean Non-Abelian Composition | 6/6 | 4/4 | **PASS** | Living Non-Abelian **`97.99%`** atomic / **`96.21%`** strict 2-hop / **`95.12%`** strict 4-hop (`min_comm = 1.734`) vs Abelian `48.71% / 27.09% / 29.12%` (`max_comm = 7.85e-17`) vs Spectral `22.41% / 18.35% / 14.75%` vs Direct Lookup **`0.0% / 0.0% / 0.0%`** |
| **Gate 3** — Living `CliffordCLR` Under `~25–26%` Contradictory Outliers | 5/5 | 4/4 | **PASS** | Living Non-Abelian **`97.02%`** atomic / **`96.04%`** strict 2-hop / **`93.00%`** strict 4-hop vs Frozen `40.69% / 25.17% / 26.75%` vs Frozen MatchedMeanK `38.43% / 26.17% / 27.25%` vs Abelian `39.10% / 20.22% / 22.63%`; `K_clean = 1.590` vs `K_corrupt = 0.185` (`8.59×` overall, `min = 3.61×` across `8/8`; **`83.09%`** mean within-world melt, `189/218 = 86.70%` pooled) |
| **Gate 4** — `G2` Cross-Factor & Within-World Corruption Breakdown | 6/7 | 2/4 | **FAIL** | **Gate 4A:** `7/8` worlds **`100.00% / 100.00%`** (`xcomm ≤ 0.0051`, `xblk ∈ [4.90, 6.59]`); `1/8` (`G4A_S_3xD_5_3`) `35.71% / 30.00%` (`xcomm = 2.7237`) vs Abelian `73.21% / 58.00%`; means **`91.96% / 91.25%`** vs Abelian `48.22% / 31.95%` vs Spectral `16.61%` vs Direct & Commuting Lookup **`0.0% / 0.0% / 0.0%`**. **Gate 4B (`S_4`, `r = 3`, `8/8` nested replicates `0, 17, 51, 153`):** Living `100.00% → 100.00% → 26.79% → 4.76%` vs Frozen `100.00% → 18.45% → 6.55% → 3.57%` |

### Exact Paired Sign Tests (Holm–Bonferroni Step-Down Within Each Family, `n = 8`)

| Family / Test ID | Comparison | Mean A | Mean B | Diff | W/L/T | `p_raw` | `p_holm` | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| `F1_1` | Gate 2 Living vs Abelian (held atomic) | 97.99% | 48.71% | +49.28 pp | 8/0/0 | 0.003906 | 0.015625 | PASS |
| `F1_2` | Gate 2 Living vs Abelian (strict 2-hop) | 96.21% | 27.09% | +69.12 pp | 8/0/0 | 0.003906 | 0.015625 | PASS |
| `F1_3` | Gate 2 Living vs Abelian (strict 4-hop) | 95.12% | 29.12% | +66.00 pp | 8/0/0 | 0.003906 | 0.015625 | PASS |
| `F1_4` | Gate 2 Living vs Spectral (strict 4-hop) | 95.12% | 14.75% | +80.38 pp | 8/0/0 | 0.003906 | 0.015625 | PASS |
| `F2_1` | Gate 3 Living vs Frozen (held atomic) | 97.02% | 40.69% | +56.32 pp | 8/0/0 | 0.003906 | 0.015625 | PASS |
| `F2_2` | Gate 3 Living vs MatchedMeanK (held atomic) | 97.02% | 38.43% | +58.58 pp | 8/0/0 | 0.003906 | 0.015625 | PASS |
| `F2_3` | Gate 3 Living vs MatchedMeanK (strict 4-hop) | 93.00% | 27.25% | +65.75 pp | 8/0/0 | 0.003906 | 0.015625 | PASS |
| `F2_4` | Gate 3 Living vs Abelian (strict 2-hop) | 96.04% | 20.22% | +75.82 pp | 8/0/0 | 0.003906 | 0.015625 | PASS |
| `F3_1` | Gate 4A Living vs Abelian (quadrant atomic) | 91.96% | 48.22% | +43.74 pp | 7/1/0 | 0.035156 | 0.070313 | **FAIL** |
| `F3_2` | Gate 4A Living vs Spectral (quadrant atomic) | 91.96% | 16.61% | +75.35 pp | 8/0/0 | 0.003906 | 0.015625 | PASS |
| `F3_3` | Gate 4A Living vs Abelian (cross-factor) | 91.25% | 31.95% | +59.30 pp | 7/1/0 | 0.035156 | 0.070313 | **FAIL** |
| `F3_4` | Gate 4B Living `p = 0.25` vs `p = 0.75` (within-world) | 100.00% | 4.76% | +95.24 pp | 8/0/0 | 0.003906 | 0.015625 | PASS |

### Verbatim Post-Run Audit Guardrails

> **MEASURED (Audited) — Honest partial pass.** NA-1 passed Gates 1–3 and failed Gate 4. The sealed overall verdict is FAIL, with 3/4 gates, 22/23 checks and 10/12 Holm-adjusted comparisons passing. The two failed comparisons remain binding.

> **PROVEN (Lean 4).** The eight companion theorems establish exact mathematical statements under their stated premises. They do not establish convergence of the production solver, empirical discovery from sparse observations, or universal decoding accuracy. The Q₈ obstruction excludes exact injective homomorphisms into O(3), without imposing a universal approximate-decoding ceiling.

> **MEASURED (Audited).** Living CliffordCLR adaptation outperformed both preregistered frozen controls under the tested contradictory-outlier intervention. The measured selective weakening supports the proposed mechanism within these worlds. Universal necessity of adaptive couplings remains open.

> **MEASURED (Audited).** Seven of eight structured product worlds achieved perfect quadrant and cross-factor prediction. The remaining world exhibited substantial cross-factor noncommutation and failed both comparisons against the Abelian control. Predictive success does not establish strict block-diagonal representation recovery. Glassy trapping remains a hypothesis.

> **MEASURED (Audited).** The nested corruption sweep demonstrates a strong within-world breakdown between the tested corruption levels. Its discrete sampling does not establish an exact critical point or thermodynamic phase transition.

> All sealed held-out atomic keys were disjoint from clean and corrupted observations. Zero direct and commuting lookup accuracy applies to the preregistered clean endpoints. Corrupted multi-hop walks can reach correct targets accidentally.

### Custody Trail & Artifacts

- **Branch:** `research/na1-nonabelian-composition`
- **`PIN` Commit:** `f98de0ebfe613c1ad1e7a3e8e3be43ceb7c0e530` (13-file bundle SHA-256 `cece09637ff378c1498bbd29406bdfd5f794a97e2f81ef011da3b98b035da752`)
- **`ARCHIVE` Commit:** `98dba9cfb062cb4eefc2296524053074e27d343a` (`ARCHIVE^ == PIN`, adding strictly the 4 sealed archive files)
- **Archived Sealed Digests (`results/nonabelian_symmetry_composition/nonabelian_symmetry_composition/`):**
  - `per_world.jsonl`: `55e63641d3628b4558a6052c6160748a6d47b787f7c89fac08e3ea0ffd68d9d3`
  - `raw_arrays.npz`: `35a1741d90ed93938162eabceff4572ef4945c06536aa5dbfe82201f36eaa1e9`
  - `summary.json`: `45c8c97cb59d350095b3ba56608d64d48799c3363a2a5f01f269aee4e1f1960a`
  - `receipts.sha256`: `f9d52dab70f280b0d33e8ef5863d3e6078eb36f0fd2fea05e91f3c756bbb4ae2`
- **Formal Lean 4 Source (`../nonabelian_symmetry_composition_proof/NonAbelianSymmetryComposition.lean`):** `35c6d573c28ad42d6101e3389882cbb9ebf0ac9e0dca51d425af3973b60f7353`
- **Interactive Dashboard:** `results/nonabelian_symmetry_composition/nonabelian_symmetry_composition/comparison.html`
- **Protocol, Replay, & Reviews:** `PROTOCOL.md`, `REPLAY.md`, `REVIEW.md`, `POST_RUN_REVIEW.md`
- **Independent Audit Threads:**
  - Pre-Run Round 1: [NA-1 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A049c302e-9795-4d4f-b231-885609c6fe3a%3Adelegate-task%3Ana1-prerun-review-r1-astra)
  - Pre-Run Round 2: [NA-1 Pre-Run Adversarial Review (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A2c6e8292-3bd6-41ca-bf47-33e31265d5e1%3Adelegate-task%3Ana1-prerun-review-r2-astra)
  - Post-Run Audit: [NA-1 Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Aa0d12535-bba9-48a8-a273-e3f5219400ed%3Adelegate-task%3Ana1-postrun-audit-astra)
