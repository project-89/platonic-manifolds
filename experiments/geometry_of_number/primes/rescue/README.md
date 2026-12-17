# When checking a product helps

## Story Emerging from the Data

Could we recover counts the reader declined to give without accepting more mistakes? **It worked on the main test but made things worse when too few clues survived.** Rounding had already found the right counts in many rejected tables. Checking the products caught bad guesses at higher noise, yet a hidden multiplication fact could make a repeated ingredient look like a new one. The next test should ask for a product that would distinguish those explanations.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-P3.** [Locked plan](PROTOCOL.md) · [Cold review](REVIEW.md) · [Independent rescore](POST_RUN_REVIEW.md) · [Compare every arm](../../../../results/geometry_of_number/primes/rescue/comparison.html) · [Full results](../../../../results/geometry_of_number/primes/rescue/run/report.json) · [Replay](REPLAY.md).

### How much came back?

**PRELIMINARY / EXPLORATORY · Masked rescue PASS.** At the locked 90 µrad per sign, the unchanged [R-P2 reader](../robustness/measure.py) issued 23/48 complete, correct tables. Rescue issued 44/48 (91.7%), a gain of 43.75 percentage points. That clears both the 75% recovery and 20 percentage point improvement thresholds. Rescue filled 88 rows with no new wrong rows or tables. Rounding alone gave those same answers here. There were no wrong rounded tables to block at this level.

| Standard masks at 90 µrad, living | Correct tables before → after | Correct rows before → after |
|---|---:|---:|
| 2 ingredients, cap 3 | 4 → 14 of 16 | 172 → 210 of 240 |
| 3 ingredients, cap 2 | 3 → 14 of 16 | 314 → 364 of 416 |
| 4 ingredients, cap 1 | 16 → 16 of 16 | 240 → 240 of 240 |
| Total | 23 → 44 of 48 | 726 → 814 of 896 |

**Post-run description.** Of the 88 recovered rows, 81 failed only the 5% fit tolerance. The other 7 also exceeded the .20 coefficient tolerance. For example, in [317000](../../../../results/geometry_of_number/primes/rescue/run/317000.json.gz), path 0, site 4, the estimates (2.788, 2.883) missed the fit tolerance at 6.81%. Rounding to (3, 3) agreed with every visible product and the hidden answer. The remaining 4 incomplete readings lacked a solve, 3 due to an axis count mismatch and 1 to overlapping directions. [Diagnostic code](diagnostics.py) · [Counts](../../../../results/geometry_of_number/primes/rescue/diagnostics.json).

### What did the multiplication check add?

**PRELIMINARY / EXPLORATORY · Visible veto PASS, living arm.** The original guard can issue some rows. Rounding uses the nearest integers for every available solve. Check issues a whole rounded table only if all visible integer sums hold. Rescue fills the guard's blanks on a pass and keeps its original answers on a failure. A table earns credit only with the right generator sites and all counts correct under one common permutation. An incomplete table counts as a refusal. All rows issued in a wrong basis count as errors.

| All noisy standard masks, living | Right | Wrong | Incomplete | Coverage | Wrong / issued | Right rows | Wrong rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original guard | 64 | 0 | 128 | 33.3% | 0/64 | 1,873 | 42 |
| Round only | 121 | 16 | 55 | 71.4% | 16/137 | 2,282 | 268 |
| Check only | 121 | 0 | 71 | 63.0% | 0/121 | 2,211 | 0 |
| Rescue | 121 | 0 | 71 | 63.0% | 0/121 | 2,228 | 42 |

Out of 192 repeated readings and 3,584 rows, rescue added 57 correct tables and 355 correct rows. It preserved 42 original errors in partial tables. Withholding every inconsistent table also withheld 17 correct rows that rescue kept. The check blocked 4 wrong tables at 200 µrad and 12 at 320 µrad. Of the 16 blocked proposals, 11 used the wrong generators and 5 had the right generators with bad counts. A true rounded table necessarily passes every visible product. The check can remove errors but cannot increase the number of correct whole tables beyond rounding.

### When a wrong answer passes every check

**PRELIMINARY / EXPLORATORY · All strata HONEST NULL, living arm.** Sparse readings already fail at 90 µrad. Rescue increased wrong tables from 9 to 11 of 48 and added 3 wrong rows. Even clean, it issued 7 wrong and 0 right of 24. The standard masks had exactly as many free additive directions as true ingredients on every panel. Every sparse mask left extra directions.

| All noisy levels, living | Readings | Guard wrong | Round wrong | Check wrong | Rescue right / wrong / incomplete | New wrong rows |
|---|---:|---:|---:|---:|---:|---:|
| Sparse | 192 | 22 | 45 | 34 | 0 / 34 / 158 | 64 |
| Twin, binary key | 64 | 0 | 0 | 0 | 55 / 0 / 9 | 0 |
| Same readings, packed key | 64 | 32 | 55 | 55 | 0 / 55 / 9 | 141 |

Sparse rescue gave 17.7% coverage with 34/34 issued tables wrong. Of 12 newly accepted errors, 9 even used distinct, nonzero, nonnegative count vectors throughout. That observation alone does not establish another complete box. The paired examples supply that stronger test. They reached 85.9% coverage with 0/55 or 55/55 wrong depending on the key. The 23 added answers were all correct under one key and all wrong under the other. Clean readings gave the same split on 8/8 pairs.

**ALGEBRAIC IDENTITY · Same evidence, different truth.** Each twin has 15 sites and 21 visible products. Four binary coordinates can be read as two base-2 numbers by packing (a,A,b,B) into (a+2A,b+2B). All the visible additions agree. The packed box also contains 11 products involving carries, all hidden. In [317300](../../../../results/geometry_of_number/primes/rescue/run/317300.npz) the clean reader selected sites 0, 7, 10, 14. In the packed key, site 10 is the square of 7 and site 14 the square of 0. Only 0 and 7 are primitive. A single output for identical observations must fail under at least one key. Even a perfect measurement cannot decide between them.

**HYPOTHESIS · Next test.** Give the reader a small budget to ask whether a proposed generator has a square in the table, with explicit answers for absence. Compare targeted and random requests at the same cost. A confirmed square separates this pair of explanations. It need not identify all units or settle every possible inventory.

### Controls and scope

**PRELIMINARY / EXPLORATORY · Living advantage HONEST NULL.** All 5 arms reached 44/48 correct and 0 wrong after rescue in the primary cell. The required 5 percentage point gain over every control failed. Changing the acceptance rule explains the recovery here. Controls shared identical errors, clues and decoder settings.

| Noisy levels pooled within each mask type | Standard correct / wrong, of 192 | Sparse correct / wrong, of 192 |
|---|---:|---:|
| Living, changing bonds | 121 / 0 | 0 / 34 |
| Frozen, equal time | 121 / 0 | 0 / 33 |
| Frozen, equal pull | 121 / 0 | 0 / 34 |
| Frozen, double strength | 121 / 0 | 0 / 36 |
| Direct projector with noise | 121 / 0 | 0 / 39 |

All 56 panels passed instrument checks. The smallest live bond gain exceeded .42312. Frozen drift was zero. Maximum extrapolated gap to the quiet linearization was 3.16 × 10⁻⁶ or less, and to equal pull 5.18 × 10⁻⁷ or less. At zero noise every arm recovered 24/24 standard tables, including the visible-kernel projector. This measures finite signed responses with the same spectral filter as R-P2. It gives no evidence that the unfiltered responses reveal generators directly or that moving bonds confer a special benefit.

**PRELIMINARY / EXPLORATORY · Sampling limits.** The 3 underlying box shapes recur from R-P1 and R-P2. The 24 standard masks, 24 sparse masks and 8 twin panels use fresh permutations, mask draws, physical integrations and Gaussian error pairs. Visible mask hashes exclude exact repeats in fixed coordinates after undoing site and row order. Related arithmetic and equivalence under axis permutations remain possible. Standard masks retain about 80% of products. Sparse masks retain floor(3n/5) rows on n sites. Twin masks deliberately hide carry information. The reader never sees which type of case it receives.

Each panel has a clean reading and 2 shared noise paths scaled to 60, 90, 200 and 320 µrad per sign, for 2,520 matrix readings over 5 arms. Levels repeat paths. The twin scores reuse the very same recordings and are never pooled as separate trials. This is descriptive evidence on small finite anonymous tables. No population error bound, new arithmetic family, device calibration, prime names, ordering, prime distribution or Riemann hypothesis conclusion follows.

### Custody

**PRELIMINARY / EXPLORATORY.** All 7 development tests passed in ordinary and optimized Python before the lock. The disjoint development panel was replayed before assessment and excluded. The [ordinary run](../../../../results/geometry_of_number/primes/rescue/run-run.json) took 72.97 s and 151,633,920 bytes peak RSS. The [optimized replay](../../../../results/geometry_of_number/primes/rescue/run-replay.json) took 47.77 s and 159,563,776 bytes. All 117 deterministic files matched byte for byte. The [independent checker](independent.py) reconstructed the readings and decisions from the archives without importing the study code. Both Python modes reproduced the locked summary. The post-run descriptions and comparison chart are separate from those locked results.

- Clean source lock `76974b885340ddcc5a99dd2355b9839c91c5858d` · [Pre-run bundle](../../../../results/geometry_of_number/primes/rescue/run/lock.json) SHA-256 `4c817885acfc21b77a4c46766c402521eb133b379ff1af0cbb61688eee80c7db`
- Raw commit `b301557528f110951a45c32762a947d11158e635` · [Deterministic manifest](../../../../results/geometry_of_number/primes/rescue/run/receipts.sha256) SHA-256 `b3015ab896a63b9ee86ddbca3ded081fba26cecca61657441179eee188af9c29`
- [Report JSON](../../../../results/geometry_of_number/primes/rescue/run/report.json) SHA-256 `11501a197ebb8ece22207179e97fbfa4c50c47a0655704a9fbeabaa5c4bd701b`
- [Results checksums](../../../../results/geometry_of_number/primes/rescue/SHA256SUMS) SHA-256 `f7b63ab8cd750b328098ab4aaeb4e3aae018f5d23d255bf69b75cee378381dfb`
