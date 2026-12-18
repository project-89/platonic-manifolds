# R-X9 Pre-Run Adversarial Review Ledger (Astra `gpt-6.3-astra`, `reasoningEffort: xhigh`)

This ledger archives all three fresh, cold-start, read-only Astra pre-run adversarial reviews conducted before locking the Git commit and before opening any sealed confirmatory split (`eval_a_*`, `eval_b_*`, `eval_c_*`), together with the final circuit-breaker resolution applied prior to lock. (Absolute workstation prefixes from tool output have been normalized to repository-relative paths.)

---

## Round 1 — Full Scientific Audit (`2 P0 / 2 P1 / 4 P2` — REVISIONS REQUIRED)

### Conceptual Assessment

**REVISIONS REQUIRED.**

The experiment asks whether a living system can discover the relationship between addition and multiplication, reject misleading observations, and use what it learned to make better predictions. The mathematical foundation held up, and the main simulation behaved consistently with it in my independent checks.

The experimental controls have two consequential problems. Some controls accidentally disable learning altogether. The bond-shuffling comparison can also compare systems that reached different states before the intervention, making it impossible to attribute the resulting difference solely to the shuffled bonds.

I also found a test that generates the sealed worlds before authorization and a statistical calculation that mishandles nearly perfect recovery. Correct these before locking the source. The underlying mathematical and physical mechanisms can remain intact.

### Technical Details & Receipts

- **P0.1 — Three purportedly living controls silently freeze their bonds** (`physics.py:199–202, 284–290, 314`, `PROTOCOL.md:78`): `flat_living`, `frozen_q`, and `frozen_r` received `dK = None`. **Fixed** by explicitly mapping every living ablation and intervention arm to `"live"` CLR bond updates and adding `test_living_single_component_ablations`.
- **P0.2 — The unit suite opens the sealed confirmatory worlds** (`test_arith_clash.py:20–47`, `world.py:135–185`): `test_split_seals_and_disjointness` called `world.generate_all_splits()` with production seeds. **Fixed** via parameterized `world.generate_all_splits(seed_cfg=...)`, metadata-only `world.assert_seed_ranges_disjoint()`, `TEST_SEEDS`, and a strict runtime production-seed guard rejecting `910000..949999` across the entire unit suite.
- **P1.1 — Post-intervention restart selection destroys the matched causal comparison** (`physics.py:316–342, 408–433`, `score.py:633–655`): independent post-intervention restart selection caused `preserved_k_held` and `scrambled_k_held` to select different restarts on 6/6 test worlds. **Fixed** by adding `live_fork` and `select_at_intervention=True`, selecting the shared restart strictly from pre-intervention capital `F_at_int` at `step = 1500` across `live_fork`, `preserved_k_held`, and `scrambled_k_held`, plus Gate 1 bit-exact pre-intervention and sorted-`K` checks.
- **P1.2 — The studentized bootstrap breaks at the binary recovery endpoint** (`score.py:306–319, 339–352, 714–723`): discrete `g_exact` caused vanishing resampled SE at `21..23/24` wins and an abrupt `1/(n_boot+1)` jump at `24/24`. **Fixed** via exact two-sided McNemar (`paired_binary_mcnemar`) for Gate 6's `g_exact` endpoint and exact finite-sample zero-variance fallbacks.
- **P2.1–P2.4:** Clarified corruption denominator (`round(0.25 * n_obs_true)`) in `PROTOCOL.md`, narrowed Lean scope prose in `PROTOCOL.md` and `arith_clash_proof/README.md`, enabled full capital monitoring across all Split B & C dimensions, and upgraded `verify_full_replay` to check literal `shape`, `dtype`, and contiguous bytes.

---

## Round 2 — Targeted Verification (`0 P0 / 1 P1 / 1 P2` — REVISIONS REQUIRED)

### Conceptual Assessment

**REVISIONS REQUIRED — one substantive statistical issue remains.**

The experiment asks whether a living lattice can discover hidden arithmetic relationships and whether its adaptive bonds genuinely contribute to that ability. The repaired physical controls passed. The bonds now adapt when intended, and the intervention arms share exactly the same history before their paths diverge.

The statistical repair worked for exact prime recovery. However, two other required comparisons exhibit the same underlying failure on independently generated test worlds. More consistent success can make the statistical evidence appear dramatically weaker because the resampling calculation treats perfectly uniform samples as infinitely extreme.

I recommend correcting that remaining inference problem before locking the experiment. The physics, causal controls, split isolation and formal proof packet require no further revision from this review.

### Technical Details & Receipts

- **Closed:** `P0.1`, `P0.2`, `P1.1`, `P2.1`, `P2.2`, `P2.3`, `P2.4` — all independently verified (`PASS 10/10` unit tests in `-B` and `-B -O`, `PASS 39/39` Lean declarations in `-B` and `-B -O`, 158 test worlds / zero production exposure, full-horizon matched halfway fork `[0, 2, 3, 4, 4, 2]` on 6/6 worlds, literal byte equality on restoration).
- **Remaining P1 — Discrete bootstrap breakdown persists in Gate 6** (`score.py:354–362, 782–799`): on `so6_det_obstruction_even_vs_odd` and `so7_vs_so6_held_mul`, `22/24` positive outcomes gave `p_raw = 0.124` due to `(22/24)^24 = 0.1239` resamples having zero variance (`t_star = +inf`).
- **Remaining P2 — Complete ties incorrectly advertise `studentized_available = True`** (`score.py:291–306, 438–445`).

---

## Round 3 — Final Targeted Spot-Check (`0 P0 / 1 P1 / 1 P2` — Circuit-Breaker Resolution)

### Conceptual Assessment

**REVISIONS REQUIRED.** The revised test fixes the original problem with nearly unanimous wins. However, it can still declare a convincing advantage when frequent small gains exactly balance occasional larger losses. The resampling procedure cannot recover losses absent from the observed sample. I recommend correcting this remaining statistical issue before locking the experiment. The tie handling, regression suites, and formal receipt otherwise passed.

### Technical Details & Receipts

- **Verified:** All concentrated discrete patterns (`19/24`, `22/24`, `23/24`, `24/24`), complete-tie handling (`method = "complete_tie"`, availability `False`, `p_raw = 1.0`), `PASS 10/10` unit tests (`-B` and `-B -O`), `PASS 39/39` Lean declarations (`-B -O`), `12/12` SHA-256 digests, zero sealed confirmatory splits opened.
- **Remaining P1 — Mean-null calibration of unstudentized bootstrap on discrete support** (`score.py:393–475`, `PROTOCOL.md:102`): an admissible asymmetric mean-zero distribution (`P(+1/126)=3/7, P(+2/126)=3/7, P(-9/126)=1/7`) has probability `0.02473` of realizing no negative draws in `n=24`, exceeding the `0.01` Holm threshold.
- **Recommended correction (applied directly per Round 3 circuit breaker):** Replaced confirmatory unstudentized bootstrap on Gate 6's four bounded discrete accuracy endpoints (`d_i ∈ [-1, 1]`) with the exact finite-sample-valid fixed-$\lambda$ ($\lambda = 0.95$) bounded-mean e-value test (`paired_bounded_mean_evalue`, setting Split C to `32` worlds `940000..940031` for clean non-asymptotic power on all 4 endpoints)
  $$E = \frac{1}{2}\left[\prod_{i=1}^n (1 + \lambda d_i) + \prod_{i=1}^n (1 - \lambda d_i)\right], \qquad p = \min(1, 1/E),$$
  valid under ANY independent bounded distribution $d_i \in [-1, 1]$ with $\mathbb{E}[d_i] = 0$ by Markov's inequality ($\mathbb{E}[E] = 1$), retaining Gate 6's 6-test Holm family, keeping the bootstrap percentile CI and Wilcoxon p-value as descriptive companions, and including explicit `t_stat = None` in the complete-tie dict (closing R3-P2).
- **Circuit-breaker disposition:** All three pre-run rounds complete; core physics, causal controls, split isolation, execution-pin lock, and 39-theorem Lean 4 proof packet remained unchanged and closed from Round 2 onward. Final statistical replacement verified directly via unit and adversarial calibration regressions before Git lock.
