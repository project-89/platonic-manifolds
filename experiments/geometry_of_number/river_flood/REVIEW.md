# R-X8 Pre-Run Adversarial Reviews (Fresh Cold-Start Astra Audits)

All three pre-run reviews were executed by fresh, cold-start, read-only `gpt-6.3-astra` (`reasoningEffort: xhigh`) delegates prior to opening or executing either the confirmatory evaluation split (`EVAL_SEEDS = 121001..121160`) or the reverse-start split (`REVERSE_SEEDS = 122001..122040`). Absolute workstation prefixes in file links below have been normalized to repository-relative paths.

---

## Round 1 — Full Scientific Pre-Run Audit (`REVISIONS REQUIRED`: 2 P0, 5 P1, 4 P2)

### Conceptual assessment

The experiment asks whether a system can remember familiar landmarks while learning that the best way to travel between them has changed. The underlying mathematics is sound under its stated assumptions, and the forecasting design keeps future observations out of the predictions. However, the numerical verification examines different starting conditions from the actual experiment, and the flood-survival measurement omits the final flood encounter. Correct those issues, strengthen the causal interpretation, and make the statistical and replay procedures match the promises in the protocol before opening the evaluation split.

**Verdict — REVISIONS REQUIRED**

### Technical Details & Receipts

#### P0 — Blocking
- **P0.1 — The refinement gate checks different trajectories from the confirmatory run.** (`experiments/geometry_of_number/river_flood/run.py`, `physics.py`) — The refinement panel selects original episode indices `0–3, 40–43, 80–83, 120–123`. Both subset simulations initialize spins using their new local indices `0–15`. Consequently, 12 of 16 refinement comparisons use different initial spins from the corresponding scored `live` trajectories.
- **P0.2 — The post-flood structural endpoint is sampled one transition early.** (`world.py`, `physics.py`, `score.py`, `PROTOCOL.md`) — `Q_post` is copied before processing transition 84. The flood runs through transition 84 inclusive. Gate 4 therefore measures survival after 39 of 40 flood encounters. Similarly, the pre-flood snapshot and intervention precede the final near encounter.

#### P1 — Important reachable fixes before locking
- **P1.1 — The registered exact statistical tests are executed asymptotically.** (`PROTOCOL.md`, `score.py`) — `wilcoxon(method="auto")` selects asymptotic inference above 50 observations in SciPy 1.17.0, violating the exact-test specification; pooled bootstrap was unstratified.
- **P1.2 — External-work accounting is incomplete.** (`physics.py`, `RiverAscent.lean`) — `total_ext_work` recorded sensory-bridge activation and removal only, omitting posture clamp handoffs and cross-stage maintenance reference changes.
- **P1.3 — The Hebbian comparisons do not isolate coherence gating.** (`PROTOCOL.md`, `physics.py`) — Ungated Hebbian controls changed integration schedule, saturation law, and maintenance simultaneously; required a matched `ungated_clr` control or narrower causal claim.
- **P1.4 — The proof supports instantaneous rejection under a condition that can disappear during the encounter.** (`RiverAscent.lean`, `physics.py`, `river_flood_proof/README.md`) — Stage 1 sensory alignment can reverse a nonpositive alignment before Stage 2 begins; developmental threshold is proved for a reduced symmetrically anchored pair.
- **P1.5 — The advertised clean-HEAD lock and deterministic replay are incomplete.** (`run.py`, `PROTOCOL.md`) — `lock()` did not verify executing `HEAD == pin`, and `--check` reused saved arm outputs instead of genuinely re-executing trajectories.

#### P2 — Non-blocking notes
- Hebbian dev tuning used 8 substeps vs 12 at eval (`baselines.py`).
- Immediate recovery wording vs `[90, 120)` delayed return window (`PROTOCOL.md`).
- Runtime / peak RSS custody outside manifest (`run.py`).
- Foundation imported source modules omitted from `river_flood_proof/check.py`.

**R1 Author Resolution:** Resolved all 2 P0s, 5 P1s, and 4 P2s (`episode_ids` preservation + `coarse_vs_eval_max_diff == 0.0`, post-transition-44/84 snapshots and interventions, unified maintenance reference + exact posture & intervention work balance, matched `ungated_clr` control in Gate 4, qualified instantaneous/reduced-pair proof scope + encounter-level flood diagnostics, dev tuning at 12 substeps, exploratory `return_immediate` `[85, 90)`, `runtime.json`, Foundation source hashes in `check.py`, initial sign-flip + full `--replay`).

---

## Round 2 — Verification of R1 Fixes (`REVISIONS REQUIRED`: 0 P0, 2 P1)

### Story Emerging from the Review

**REVISIONS REQUIRED.** The experiment now follows the same bird through the numerical refinement and captures its memory at the correct moments before and after the flood. The physical accounting and matched control also look sound.

Two issues remain. The statistical test assumes that reversing an advantage is equally plausible under the null, which the experiment's own world design does not guarantee. The replay procedure can also rerun the experiment without establishing that it is executing the archived revision. Both should be corrected before locking.

### Technical Details & Receipts

**Round 2 tally — 0 P0, 2 P1 open.** Both concern the attempted R1 fixes. No additional blocking physics, Lean, causal-control or prediction-leakage defects were found.

- **RESOLVED:** P0.1 (Refinement trajectory identity), P0.2 (Snapshot and intervention timing), P1.2 (External work and capital balance), P1.3 (Matched ungated CLR), P1.4 (Rejection and reduced-pair scope), P2.1–P2.4.
- **OPEN P1.1 — Sign-flip inference requires a stronger null:** In Gate 2's pooled comparison against `uniform`, `steady_uniform` necessarily satisfies $d_e \le 0$. A zero pooled mean permits opposing nonzero stratum means and inflates sign-flip variance by $\frac{1}{n^2}\sum_i \mu_i^2$. Required fix: retain paired mean estimand and preregister a studentized, null-centered paired bootstrap within modes using fixed registered weights.
- **OPEN P1.5 — Replay bypasses the execution lock:** `--replay` and `--check` entered `process()` without verifying the executing checkout and clean `HEAD == commit` against `lock.json`, and creation did not bind `--repo` to the executing `ROOT`. Required fix: bind `--repo` to `ROOT` and verify authenticated `lock.json` + clean `HEAD` + `pre_run_bundle_sha256` before entering `process()`.
- **Nonblocking notes:** Local docstring wording on `flood_rejection_at_zero` in `RiverAscent.lean`; check intervention equality through `t=45` (`pred[:, :46]`); interpret recovery using the delayed window.

**R2 Author Resolution:** Implemented deterministic 100,000-draw stratified studentized null-centered paired bootstrap (`score.py`, `PROTOCOL.md`, plus heterogeneous composite-null calibration regression in `test_river_flood.py`), bound `--repo` strictly to `ROOT` and enforced `verify_archive_lock()` before `process()` in both `--check` and `--replay` (`run.py`, plus `HEAD~1` and external-repo rejection tests in `test_river_flood.py`), clarified `flood_rejection_at_zero` docstring (`RiverAscent.lean`, refreshed & dual-verified `receipt.json`), and strengthened intervention test to `pred[:, :46]`.

---

## Round 3 (Final) — Targeted Spot-Check (`CLEAR TO LOCK`: 0 P0, 0 P1)

### CLEAR TO LOCK

The revised experiment passes the final targeted review. The statistical test now handles situations where improvements in some environments cancel losses in others, and the execution safeguards prevent verification against the wrong version of the experiment. Both remaining blockers are resolved.

The next step is to commit the reviewed files, establish the clean execution lock, and run the preregistered experiment. No further pre-run review round is warranted.

### Technical Details & Receipts

**Round 3 verdict — 0 P0, 0 P1, 2 nonblocking documentation notes.**

| Item | Verdict | Independent verification |
|---|---|---|
| P1.1 — Statistical inference | **CLOSED** | Verified within-stratum centering, fixed weights, studentization, both confidence intervals, descriptive Wilcoxon and gate-wise Holm adjustment. The heterogeneous composite-null regression rejected 5/120 trials (4.17%). Independent recomputation using 100,000 draws reproduced the raw p-value exactly and both intervals within `1e-16`. |
| P1.5 — Execution-pin binding | **CLOSED** | Verified rejection of an external checkout, genuine `HEAD~1` ancestor and dirty scoped tree. Confirmed manifest, commit, bundle, file digest and physics-parameter checks. Independently verified that lock rejection prevents `process()` entry in both `--check` and `--replay`, under both Python modes. |

#### Nonblocking P2 documentation notes (recorded without post-review edits to locked files)
- **Confidence interval terminology (`PROTOCOL.md`):** Equal-tailed bootstrap-$t$ quantiles (`ci95`) and absolute-value $|T^*|$ two-sided $p$-values can differ slightly under strong asymmetry; no gate consumes `ci95`.
- **Asymptotic qualification (`PROTOCOL.md`):** Second-order $O(n^{-1})$ bootstrap-$t$ accuracy requires standard Edgeworth/Cramér smoothness conditions beyond finite fourth moments alone.

#### Verified Pre-Lock SHA-256 Hashes
- `experiments/geometry_of_number/river_flood/score.py`: `88a586e53e56932357f2782b847d76c6b731f1e5c6484c3b220b2f8568860cfb`
- `experiments/geometry_of_number/river_flood/run.py`: `01f71ecc49bcbe6237440658c744ec5e7e3f57085de8af58c4ae8aad3d29dddc`
- `experiments/geometry_of_number/river_flood/PROTOCOL.md`: `64270df8843d7bd656f8359fda178c8f7c5926ea3e40b7789a5563134e7e9b25`
- `experiments/geometry_of_number/river_flood/test_river_flood.py`: `6293a9d7bbff0d28396486fd5afb68f9cdcd431ce56253ed583abbc7a7fba102`
- `experiments/geometry_of_number/river_flood_proof/RiverAscent.lean`: `72cb2b275154133b0e5b6dee2ccde68a5cb052000ce910756671016811a055c1`
- `experiments/geometry_of_number/river_flood_proof/receipt.json`: `6693f00a53499c8850e7b33d36482717b4b2c4cf458537d97e270318ad5dad03`
- Base HEAD before lock commit: `d48774c4db6747093c2b967b468635e1a4a65539`
- Verified Foundation pin: `bd996ab3879e9ecc0c87df4bdaac0313d886297e`
- **Final disposition — CLEAR TO LOCK.**
