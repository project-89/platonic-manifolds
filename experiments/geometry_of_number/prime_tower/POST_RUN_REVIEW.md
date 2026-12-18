# Experiment R-X11 Independent Post-Run Audit

**Auditor:** `gpt-6.3-astra` (`reasoningEffort: xhigh`, cold-start read-only audit)  
**Verdict:** **`ARCHIVE VERIFIED`** (`0 P0 / 0 P1 / 0 P2`)  
**Empirical Evidence Tier:** `MEASURED (Audited)` — Overall pre-registered conjunction **`FAIL` (`3/6` gates passed)**, with all honest failures preserved verbatim.

---

## Story Emerging from the Post-Run Audit

**ARCHIVE VERIFIED.** The experiment asked whether a living geometric system could discover arithmetic structure, preserve what it had already learned as it grew, and distinguish reliable connections from misleading ones.

The result is mixed. The system preserved its earlier organization remarkably well during growth, and its changing connections retained genuinely useful information. But preserving that organization came at a cost to new predictions. In some runs, distinct numbers settled into nearly identical positions, while another run failed to settle completely onto the number line.

These failures survived independent verification. They are genuine experimental negatives. The next research priority is understanding how the system can escape these incomplete arrangements while retaining the useful structure it has already discovered.

---

## Technical Details & Receipts

### 1. Provenance & Formal Custody

| Check | Independent Audit Result |
|---|---|
| Pre-run lock commit (`PIN`) | `ed6207d0633391082ee1869e25ffcdfa4ac70092` |
| Immutable raw archive commit (`ARCHIVE`) | `775d1a25c5ad646e930e7bd0a17bb064d8d284f7` (clean, direct child of `PIN`) |
| Experiment & proof diff (`PIN..ARCHIVE`) | Empty (`0` source edits) |
| Foundation commit | `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` (clean) |
| Bundle digests | `10/10` matched (`77eb034bcb6f9b86752bdaf8410e9defed54accd5a22070e541e6b4d8e337573`) |
| Archived checksums | `5/5` matched (`receipts.sha256`) |
| Workstation path leaks | Zero |
| Lean 4 kernel (`PrimeTower.lean`) | `32/32` public declarations independently verified via stdin (`0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]`) |
| Unit & invariant test suite | `7/7` passed |
| Final R2 fixes | Verified (`run.py` inheritance guard survives `-O`, post-inheritance perturbation absent, Gate 4 errors uncapped, `prime_tower_proof/README.md` wording exact) |

### 2. Independent Statistical Reconstruction & Replay

- Rebuilt all scoring calculations independently from `results/geometry_of_number/prime_tower/raw_results.json` without invoking `score.py`:
  - All `65/65` gate checks and `65/65` summary statistics matched.
  - All `23` confirmatory and `17` exploratory comparisons matched (means, medians, stds, win/loss/tie counts, exact sign-test $p$-values, Holm corrections, Wilcoxon $p$-values, deterministic 10,000-resample bootstrap CIs).
  - Independently reconstructed `verdict.json` (`291c8e4bd4cbdab19915d9ad143a7e87f04de56b219c39fba26cd0673d0c95b1`) and `summary.json` (`aaa29ac32c658c51efb8c48526f54cdea75662d9b5bee6e4d365641fa9a520b5`) matched **byte for byte**.
  - All `106` distinct production seeds (`400001..400106`) verified disjoint from `DEV_SEEDS` (`490001..490010`), all observed/held-out keys disjoint, and all values finite.
- Spot-check per-world replay matched bit-exact on production seeds `400001`, `400007`, `400043`, `400066`, `400071`, and `400091` across all 6 gates, plus **all `80` archived arrays** in `raw_arrays.npz` (`x(30)`, `y(30)`, `lam(6)`, `K(122)` across all 20 Gate 4/5 worlds) regenerated **byte for byte**!
- Full suite `-B -O` deterministic replay separately verified `REPLAY PASS (100% BIT-EXACT across all artifacts)` in `511.8s` (`pin=ed6207d06333`).

### 3. Independent Failure Diagnosis (`PRELIMINARY / EXPLORATORY`)

- **Compact partial-shadow trapping (Gates 2 & 6):** On Gate 2 seed `400042` (`mean_cos = 0.95143` between residues separated by `6`) and Gate 6 seed `400091` (`mean_cos = 0.99904` on that same separation, with all 17 incorrect finite predictions landing on their `mod 6` quotient neighbor), compact $SO(8)$ settled into a partial $\mathbb{Z}_6$ quotient shadow collapsing the $p = 5$ fiber.
- **Clean transverse settling defect (Gate 4 seed `400066`):** Reproduced `max|y| = 0.12661237`; halving $\Delta t$ on the winning initial replica still produced `0.12661533` with vertex `29` (an isolated prime $> 30/2$ carrying zero multiplicative edges inside $\{1..30\}$) remaining displaced near position `6`. This confirms a genuine metastable 2D settling defect rather than a coarse-step numerical artifact.

### 4. Defensible Claim Boundaries

- **PROVEN (Lean 4):** Conditional affine rigidity ($\lambda_S = 0, \lambda_p = \log p$, emergent zero $u_0$), quotient blindness of $\mathrm{PR}(G)$ vs InfoNCE $\log p$ erasure, constructive orthogonal $O(8)$ $\mathbb{Z}/30\mathbb{Z}$ witness, and continuous-time ascent (including bounded time-dependent schedules) under stated premises.
- **MEASURED (Audited):** Online growth preserved fixed-subspace $\mathbb{Z}_6$ structure (`0.9536` vs `0.0291` cold) and beat remaining at $D=4$ (`0.5722` vs `0.2389`, `19/20`), while cold-start $D=8$ reached substantially higher new-task accuracy (`0.9750`), documenting a clear retention–plasticity trade-off. Matched causal bond-memory forks showed settled couplings carry transferable edge-specific memory on the same corrupted graph (`0.9382` preserved / `0.9294` live fork vs `0.1559` scrambled, `20/20`, $p_{\mathrm{Holm}} = 3.81\times 10^{-6}$); generalization to new graphs remains untested.
- **FALSIFIED / RETIRED at registered thresholds:** Gate 2 flat-CLR held-out floors (`89.58% < 90%` clean, `83.33% < 85%` corrupted), Gate 4 clean mean transverse flatness (`0.0158 > 0.010`), and Gate 6 finite-place margin over frozen bonds (`75.31%` vs `66.25%`, $p_{\mathrm{Holm}} = 0.0547$) failed as registered and are preserved permanently without modification.
- **Non-claims:** Zero claim toward the Prime Number Theorem, the Riemann Hypothesis, nontrivial zeta zeros, or a global adelic product formula.
