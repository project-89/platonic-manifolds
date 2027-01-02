# Experiment NA-3 — Compactification Double Dissociation, Partial Factor Quarantine & Non-Isomorphic Cross-Group Streaming

## The Story Emerging from the Data

We tested two open questions left behind by our previous living-lattice study. First, when we temporarily give a self-adjusting coupled-oscillator lattice extra spatial dimensions to help it untangle difficult composite symmetry rules, do we truly need both steps—expanding outward and then compactifying back down—or could we skip one? Second, in a continuous stream where observations evolve without labels, timers, or shift detectors, can the lattice selectively quarantine corruption aimed at just one independent symmetry subsystem while keeping the other subsystem intact—and can it reorganize cleanly when the world switches between completely incompatible symmetry groups?

The confirmatory test on untouched sealed worlds came back honestly mixed, and the exact pattern of passes and misses taught us something sharper than an all-green check ever could.

The clearest triumph was selective protection of an unaffected subsystem. When corruption targeted one independent half of a composite world while leaving the other half completely intact, the living lattice kept its internal temperature calm, selectively melted away the poisoned connections, and preserved the intact subsystem far better than frozen controls—even beating an oracle-matched uniform frozen lattice forked from the exact same starting crystal on every single world. When that same subsystem instead underwent a genuine coherent shift, the lattice kept the untouched subsystem intact, adapted smoothly to the new rule, and achieved strictly higher internal order than under matched corruption on every world.

For dimensional expansion and compactification, the core tradeoff showed up cleanly, with a revealing caveat. On clean composite worlds, temporary extra dimensions dramatically increased the yield of perfectly untangled crystals relative to staying flat—even against an orientation-matched flat baseline. Conversely, when we over-expanded the lattice and fed it non-duplicate replacement corruption, leaving the extra dimensions open let the lattice memorize the bad observations and collapse, while compactifying back down rescued accuracy by a huge margin on every world and beat frozen and commuting controls cleanly. However, over-expanding all the way to half the system size under heavy corruption still left a real accuracy tax after compactification compared to never over-expanding at all: the extra dimensions soaked up enough corruption before shrinking that compactification could not erase all of the distortion on its own.

Finally, switching between completely non-isomorphic symmetry groups proved genuinely harder than relabeling the same group. The lattice stayed stable under poisoning, fired its autonomous thermostat and cooled itself back down when the new group arrived, melted lingering old connections, and crushed commuting baselines on every world. Yet during the mixed transition window, it fell short of its pre-registered accuracy bar and lost to the frozen control on the two runs transitioning from a tightly coupled monolithic symmetry group into a split product group—revealing a concrete structural bottleneck where strong inherited bonds resist splitting into commuting factors.

Taken together, the experiment confirms selective living-bond quarantine, confirms that compactification rescues an over-expanded lattice from outlier memorization, and maps out two crisp next frontiers: keeping dimensional expansion strictly moderate rather than excessive under corruption, and testing how a living lattice overcomes structural inertia when a monolithic symmetry must factorize into independent parts.

---

## Technical Details & Receipts

- **Evidence Tiers:**
  - **Formal Companion (`NonAbelianCompactificationAndCrossGroup.lean`):** `PROVEN (Lean 4)` (`6/6` public theorems, `0 sorry`, `0 admit`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `-DwarningAsError=true`).
  - **Confirmatory `SEALED` Suite (`[9,200,000, 9,300,000)`):** `MEASURED (Audited)` — **HONEST MIXED OUTCOME** (`overall_pass = False`, `1/5` composite gates, `19/25` checks, `15/16` pre-registered within-family Holm–Bonferroni tests).
- **Cold-Start Independent Audit Disposition:** `AUDIT PASSED WITH GUARDRAILS` (`0 P0 / 0 P1 / 1 P2`; see [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)).
- **Interactive Comparison Dashboard:** [`comparison.html`](../../results/nonabelian_compactification_and_crossgroup_streaming/nonabelian_compactification_and_crossgroup_streaming/comparison.html) (zero external CDNs).

### Git Custody & Cryptographic Receipts

| Artifact | Value / SHA-256 |
|---|---|
| Branch | `research/na3-compactification-and-partial-shifts` |
| `PIN` commit | `595befab382ba9419c790202fc81e829475c2b8a` |
| `ARCHIVE` commit (`ARCHIVE^ == PIN`) | `553a1814279d0389f8102ce2b695c4753ee0a64d` |
| Canonical 12-file `source_bundle_sha256` | `0ad4ce7d3421d0e219a8dc0d523af9423fac7721c55cc777c5724200580147ad` |
| Lean 4 source (`NonAbelianCompactificationAndCrossGroup.lean`) | `c9b0e562e3a040aa36cdb8845fb1a647d74be38c0d002b2138c6a10c3eb65a8d` |
| Lean 4 receipt (`receipt.json`) | `928899929869fa8b3857b1240c9e41ae95fa9d12462391264e59f7bfa07263be` |
| Archived `per_world.jsonl` | `98b271f82ab5f26cf068c254aff6ff397b0844d1eb67e3f761ce004b23e09201` |
| Archived `raw_arrays.npz` (`108` arrays / `8,810` values) | `9e9526d71b7012ba3caa726615d4f13c2afa4b4083507350fe5dc9b240752624` |
| Archived `summary.json` | `fc17ba6591f64111e4321485479089fac1547ed382aa989d2804ad2813bd8647` |
| Archived `run_metrics.json` (`744.269s`, `232.22 MiB`, `8` workers) | `a315122cbacf7403888fc4f13a4f7d1613f0675c1e1432f4a0bbef3aeda85865` |
| Dual-mode sealed replay (`-B -O` & `-B`) | Byte-identical `per_world.jsonl` & `raw_arrays.npz`; identical `summary.json` modulo `git_head` (`9ee09597...`) |

### Confirmatory `SEALED` 5-Gate Summary (`N = 36` Fresh Worlds)

| Gate | Checks | Holm | Composite Verdict | Key `SEALED` Metrics |
|---|---:|---:|---|---|
| Gate 1 (`gate1_formal_and_dim_sweep`, `N = 4`) | `4/5` | — | **FAIL** | `6/6` witnesses, `0.0` gauge err, `1.07e-14` perm err; `Stay` drops `0.9925 -> 0.4350` (`min drop 0.39`); `KK` `k=4` `0.9975`, `halfN` `0.7325` (`+0.2975` vs `Stay`, `min +0.05` missed `> 0.10`); `Native` `0.8825`. |
| Gate 2 (`gate2_expansion_isolator`, `N = 8`) | `4/5` | `4/4` | **FAIL** | `KK = 0.9955 / 0.9891` (`39/192` perfect = `2.79x O`, `3.25x SO`, `6/8` replica-mean wins vs `SO` missed `>= 7/8`); `Stay = 1.000 / 1.000` (`44/192` = `3.14x O`, `3.67x SO`, `8/8` wins vs `SO`); `Native O = 14`, `Native SO = 12`; `Abelian = 0.2180`; lookups `0.0`. |
| Gate 3 (`gate3_compactification_isolator`, `N = 8`) | `3/5` | `4/4` | **FAIL** | `KK = 0.8542` atomic / `0.7275` 4-hop (`min Kr = 2.4885` missed `>= 2.50`, `median = 4.28x`) vs `Stay = 0.4731 / 0.2938` (`+0.4338`, `8W/0L/0T`), `Frozen = 0.4238`, `Abelian = 0.2675`, `Direct-Lookup = 0.0`; `Native = 0.8828 / 0.8375` (`-0.1100` compactification tax). |
| Gate 4 (`gate4_partial_factor_quarantine`, `N = 8`) | `5/5` | `4/4` | **PASS** | `A = 1.000`; `B1 = 0.8693 F1` (`min Kr = 3.47x`, `mean Kr = 14.72x`; `D_4xD_4` lows `0.4000, 0.7381`) vs `Frozen = 0.3682`, `End-of-A Matched-K = 0.5061`, `Abelian = 0.4050` (all `8W/0L/0T`); `B2 = 0.9333 F1 / 0.8836 F2_new`, `F_obs(B2) > F_obs(B1)` `8/8`; `cold_living` `B1 = 0.9161`, `B2 = 0.8808 / 0.8586`; cumulative lookup `0.0`. |
| Gate 5 (`gate5_crossgroup_streaming`, `N = 8`) | `3/5` | `3/4` | **FAIL** | `A = 0.9825`, `B = 0.9513` vs `0.4563 Frozen` (`8W/0L/0T`), thermostat `0.0016 -> 0.3000 -> 0.00004` (`8/8`), `C1` capital `8W/0L/0T`, `C1` melting `min 1.76x / mean 4.68x / melt 0.6176`, `C2 = 0.8938` vs `0.4225 Abelian` (`8W/0L/0T`); missed `C1 >= 0.75` (`0.6913`), `C2 >= 0.90` (`0.8938`), and `F4_2` (`6W/2L`, `p = 0.1445`, both losses on `S_4 -> A_4 x Z_2`); `Frozen C2 = 0.9313`; `cold_living` `C1 = 0.6113 / C2 = 0.8288`. |

### Pre-Registered Within-Family Holm–Bonferroni Table (`15/16` Passed)

| ID | Comparison | Mean Diff | W/L/T | `p_raw` | `p_holm` | Verdict |
|---|---|---:|---|---:|---:|---|
| `F1_1` | Gate 2: `KK > Abelian` cross-factor | `+0.7711` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F1_2` | Gate 2: `KK > Native O(r)` replica mean cross | `+0.1498` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F1_3` | Gate 2: `Stay > Native O(r)` replica mean cross | `+0.2258` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F1_4` | Gate 2: `Stay > Abelian` cross-factor | `+0.7820` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F2_1` | Gate 3: `KK > Stay` atomic | `+0.3811` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F2_2` | Gate 3: `KK > Stay` 4-hop | `+0.4338` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F2_3` | Gate 3: `KK > Frozen` 4-hop | `+0.3038` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F2_4` | Gate 3: `KK > Abelian` 4-hop | `+0.4600` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F3_1` | Gate 4: `Living > Frozen` `B1` preserved `F1` | `+0.5012` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F3_2` | Gate 4: `Living > Matched-K` `B1` preserved `F1` | `+0.3632` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F3_3` | Gate 4: `Living B2 > Living B1` `F_obs` | `+9.8483` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F3_4` | Gate 4: `Living > Abelian` `B1` preserved `F1` | `+0.4644` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F4_1` | Gate 5: `Living > Frozen` Phase `B` stability | `+0.4950` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| **`F4_2`** | **Gate 5: `Living > Frozen` Phase `C1` plasticity** | **`+0.2038`** | **`6/2/0`** | **`0.144531`** | **`0.144531`** | **FAIL** |
| `F4_3` | Gate 5: `Living > Abelian` Phase `C2` new group | `+0.4713` | `8/0/0` | `0.003906` | `0.015625` | PASS |
| `F4_4` | Gate 5: `Living C1 > C1_incoherent75` `F_obs` | `+3.4675` | `8/0/0` | `0.003906` | `0.015625` | PASS |

### Mandatory Scientific Guardrails (Verbatim from Cold-Start Audit)

1. **Overall verdict.** NA-3 is a MEASURED (Audited) honest mixed outcome. `overall_pass=False`, 1/5 composite gates, 19/25 checks and 15/16 preregistered within-family Holm–Bonferroni tests passed. Gate 4 alone passed its complete conjunction. All six failed checks and the unsuccessful statistical comparison remain part of the result.

2. **Formal scope.** The six PROVEN (Lean 4) theorems certify exact analytical statements under their stated premises. Finite-step convergence, floating-point implementation fidelity, empirical accuracy, selective retention and successful cross-group reorganization remain empirical questions. The formal results do not confer an empirical gate pass.

3. **Dimensional sweep.** Gate 1 failed. Moderate expansion produced mean four-hop accuracy 0.99750 for KK and 0.99250 for Stay. At half-N expansion, KK recovered 0.73250 against Stay at 0.43500, with mean improvement 0.29750. Seed 9200102 improved by only 0.05, missing the required strict improvement above 0.10. Native-r averaged 0.88250, leaving a 0.15000 absolute over-expansion cost after compactification.

4. **Expansion and orientation.** Gate 2 failed despite 39/192 perfect KK replicas and 44/192 perfect Stay replicas against 14/192 native O(r) and 12/192 native SO(r). KK won replica-mean cross accuracy against native SO(r) on only 6/8 worlds, below the required 7/8. Stay won 8/8. The significant Family 1 native comparisons use O(r). The stronger orientation-matched KK criterion remains unmet.

5. **Compactification and native-r.** Gate 3 failed. Under nominal 18% non-duplicate replacement corruption, KK achieved 0.85417 atomic and 0.72750 four-hop accuracy against Stay at 0.47309 and 0.29375. Both KK means missed 0.90. Native-r achieved 0.88281 and 0.83750, exceeding KK by 0.11000 in mean four-hop accuracy and winning that endpoint on 6/8 worlds. Compactification substantially mitigated excessive expansion while leaving a measurable cost relative to native-r.

6. **Coupling and spectral limits.** Gate 3's minimum clean-to-corrupt coupling ratio was 2.4884922901944115 on seed 9200301, below the locked 2.50 threshold. The KK median of 4.28274 exceeded Stay's 2.27949. The mean discarded spectral energy fraction was 0.58504. Theorem 2 requires a clean-subspace lower bound and sufficiently low tail energy for Rayleigh separation, with vanishing cross-covariance additionally required for exact eigenvector localization. Its premises were not established for the corrupted production worlds. Recovery combines dimensional reduction and subsequent living dynamics.

7. **Partial-factor preservation.** Gate 4 passed all five checks. B1 mean Factor-1 preservation was 0.86935, with every actual-corruption coupling ratio above 2.0 and a minimum of 3.47361. The two D_4 × D_4 worlds retained only 0.40000 and 0.73810. B2 achieved mean Factor-1 preservation 0.93331 and new Factor-2 accuracy 0.88363. These are aggregate successes with material individual failures.

8. **Realized poisoning and matched controls.** Gate 4 targeted half the generator channels. Actual incorrect targets averaged 34.10% of all B1 observations and 59.55% of Factor-2 observations across worlds. The pooled counts were 498/1,411 and 498/810 respectively. B1 and B2 matched observation-key multiplicities and recurring Phase-A triples. The uniform frozen control forked the identical living Phase-A state and used the living B1 mean coupling for both branches. Only B1 has a branch-specific oracle mean match.

9. **Cold living control.** Gate 4 cold_living exceeded living_thermo on B1 mean Factor-1 preservation, 0.91607 versus 0.86935. Its B2 preservation and new-factor means were 0.88084 and 0.85862. Gate 5 cold_living achieved 0.91750 on B, 0.61125 on C1 and 0.82875 on C2. These descriptive controls leave the necessity and general superiority of autonomous heating unresolved.

10. **Cross-group accuracy.** Gate 5 failed. Living A and B achieved 0.98250 and 0.95125. C1 achieved 0.69125 against the required 0.75, and C2 achieved 0.89375 against the required 0.90. The C1 living-versus-frozen comparison recorded 6W/2L/0T, raw and Holm-adjusted p = 0.14453125. Both losses occurred on S_4 → A_4 × Z_2, with 0.68 versus 0.83 and 0.41 versus 0.45. Frozen C2 averaged 0.93125, exceeding living C2. General cross-group adaptation superiority remains unconfirmed.

11. **Thermostat and capital.** Gate 5 showed stronger autonomous activation on C1 than B in 8/8 worlds, mean C1 terminal temperature 0.00004205, minimum new-to-old coupling ratio 1.75806, mean ratio 4.68166 and mean old-edge melt fraction 0.61765. Coherent C1 exceeded matched incoherent capital on 8/8 worlds. Fresh incoherent corruption averaged 71.32% after preserving inherited triples. These results support an internal dynamical response and coherent-capital advantage. They do not establish reliable behavioral reorganization or a monotonic intelligence law.

12. **Lookup and statistical scope.** Gate 5's 0/800 coverage refers to complete cumulative exact-triple four-hop paths. The 800 sampled queries comprise 764 distinct within-world query instances, and 8/168 individually held new-law atomic triples had appeared in earlier observations. The paired experimental unit is the world. Gate 5 covers six ordered non-isomorphic transitions with two additional replicates. The 15 successful tests each produced 8W/0L/0T and within-family Holm p = 0.015625. These findings establish the registered comparisons on the tested worlds and leave broader generalization open.

13. **Immutable negative custody.** Preserve the PIN, ARCHIVE, raw measurements, failed thresholds, unsuccessful comparisons and all controls permanently. Any revised expansion schedule, new cooling mechanism, threshold change or confirmatory interpretation requires a separately preregistered experiment with fresh sealed seeds.

### Reproduction

See [`nonabelian_compactification_and_crossgroup_streaming/REPLAY.md`](nonabelian_compactification_and_crossgroup_streaming/REPLAY.md) and [`nonabelian_compactification_and_crossgroup_streaming_proof/README.md`](nonabelian_compactification_and_crossgroup_streaming_proof/README.md) for exact single-threaded dual-mode replay and Lean 4 kernel verification commands.
