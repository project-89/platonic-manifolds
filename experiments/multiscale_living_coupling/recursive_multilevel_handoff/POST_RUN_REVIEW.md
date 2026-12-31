# Post-Run Independent Audit Ledger — Experiment MS-3 (`recursive_multilevel_handoff`)

- **Post-Run Audit Thread:** [MS-3 Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A896e99a5-1b14-4415-be00-748e90a0da39%3Adelegate-task%3Ams3-postrun-audit-astra)
- **Auditor:** Astra (`codex / gpt-6.3-astra`, `reasoningEffort: high`, independent cold-start cross-provider auditor)
- **Post-Run Audit Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0` blocking scientific or reproducibility defects)
- **Evidence Promotion:** **`MEASURED (Audited)`** (empirical sealed results including the honest immutable `FAIL 3/4, 45/46` overall verdict) + **`PROVEN (Lean 4)`** (`12/12` declarations under stated analytical premises)

---

## 1. Immutable Git Chain & Cryptographic Receipts

| Artifact | Commit / SHA-256 |
|---|---|
| `PIN` commit (`git_clean_at_run = true`) | `68ab6a7305800e37d4bb274132a35ac0f7042a8f` |
| `ARCHIVE` commit (`ARCHIVE^ == PIN`, 4 receipt files only) | `fe1192905a91516857ef886204168cbcef2a11ba` |
| Upstream `foundation` checkout | `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8` |
| `pre_run_bundle_sha256` (`13/13` files matched) | `2a22bc06107add44bcaf3c31fc4d978c72b5ec993bb33856600c2409b45e14de` |
| `RecursiveMultilevelHandoff.lean` (`12/12` decls, `0 sorry`) | `15586b83ecc48a432a7d4b5f71dfce00007e0a2ce721c0d7d060308d3a9175f2` |
| `receipt.json` (Lean kernel receipt) | `e72eb00155da7801b35834442dc576c4a8d6dc67640d423d3974ecb0ddef114f` |
| `per_world.jsonl` (`47` unseen sealed worlds) | `1b40fcc4c28e125ef074cb3e195dff4d6902442a14857486bc1ac955a29c82d4` |
| `raw_arrays.npz` (`120/120` finite Float64 arrays) | `3b4f62b6e1e0dc84c99f2f414e2890aab2cc88037d74af06f135cd2919a1afe6` |
| `summary.json` | `fbab81ec2a6c866c5fe9949e9321d788ec5ff9b7695887ebeabd1c97e6416fdf` |
| `receipts.sha256` | `f998bf98f5c4e20466db4802f5ae2b4493163aa1dd8e4c639719daaa9ee790cf` |
| `wallclock_bench.json` (hardware-dependent solo benchmark) | `518c1793d6563eff2370f066442c732e96d8c1c5491c106ab608d5fb69dc2dcd` |

---

## 2. Independent Verification Matrix

| Audit Check | Outcome |
|---|---|
| Git chain `ARCHIVE^ == PIN`, 4 receipt files only, `0` workstation path leaks | **PASS** |
| Pre-run `P1.3` final closure (independent `256×256` live-frame audit across `960` stepping frames) | **CLOSED — exact `0`-byte discrepancy across all `960` frames** |
| Lean 4 kernel (`-B -O` and `-B`, `-DwarningAsError=true`) | **PASS** (`12/12` declarations, `0 sorry`, standard axioms only) |
| Unit tests (`-B -O` and `-B`) | **PASS** (`11/11` each) |
| Clean-room recomputation of all `46` checks & `14` Holm–Bonferroni sign tests | **EXACT MATCH** (`45/46` checks, `3/4` gates, `14/14` Holm PASS, immutable `FAIL`) |
| Bit-exact deterministic replay (`--replay-check --workers 4`, `-B -O` and `-B`) | **PASS** (`4/4` files match SHA-256 byte-for-byte) |
| Live interleaved `A-B-C / C-B-A` single-threaded benchmark (`wallclock_bench.json`) | **PASS** (`3.67× / 2.79×` at `128²`; `9.42× / 8.02×` at `256²`; `4.15× / 4.55×` vs 2-level) |

---

## 3. Causal Localization of the Single Failed Check (`g3_living_beats_frozen_active_bonds_and_erad`)

- **Immutable Pre-Registered Result:** Living `weighted_kirchhoff_kn` beat `frozen_k_3lvl` on **`15/16`** unseen sealed worlds (`p_holm = 0.000259 < 0.05`, passing Holm!), winning those 15 worlds by `1.41×–3.85×` (sensitivity mean excluding outlier `1.963×`), and achieved lower terminal `E_rad` (`11.248 < 11.459`). However, the single outlier world `g3_lens_5200256` (`k_act_rms = 0.38028` living vs `0.03053` frozen) pulled the pre-registered arithmetic mean ratio to **`1.092×`**, below the required `>= 1.20×` cutoff, yielding an immutable Gate 3 and overall **`FAIL` (`3/4` gates, `45/46` checks)**.
- **Independent Causal Counterfactual Localization (`PRELIMINARY / EXPLORATORY` post-run diagnostic by Astra):**
  - Four active sites inside a single `4×4` interface-straddling block `(12, 16)` accounted for **`98.6355%`** of `g3_lens_5200256`'s entire living active-zone squared bond error.
  - At the final transition (`step = 219`), `frozen_k_3lvl` refined `(12, 16)` while `weighted_kirchhoff_kn` left `(12, 16)` coarse, broadcasting a single scalar directional `k_int` across fine bonds spanning the sharp `r_fast = 22.0 / r_slow = 7.5` lens boundary.
  - Independently swapping **only** that final step-`219` refinement decision (keeping both preceding trajectories untouched) cleanly swapped the error: living RMS dropped from **`0.380278 → 0.025574`**, while frozen RMS jumped from **`0.030527 → 0.380937`**.

---

## 4. Promotion Guardrails & Follow-Up Scope
1. The immutable sealed `FAIL` (`3/4` gates, `45/46` checks) and all four `ARCHIVE` receipts remain permanently unaltered.
2. Living-vs-frozen Gate 3 comparisons compare full adaptive systems whose refinement schedules evolve independently (not matched-mask plasticity isolation).
3. Live memory ratios (`4.69×` Gate 2, `5.18×` Gate 3, `12.78×` Gate 4) cover 100% of persistent solver NumPy arrays (`0`-byte frame discrepancy verified across `960` frames), symmetrically excluding Python containers, transient per-step scratch buffers, optional diagnostic histories (`tree_trace`/`snapshots`), and process peak RSS.
4. `PROVEN (Lean 4)` covers the `12` analytical theorems/lemmas under stated mathematical premises (1D weighted heterogeneous BVP, multi-level series conductance, fixed-graph Lyapunov balance, recursive kinetic ladder); the adaptive 2D runtime engine holds `MEASURED (Audited)` empirical status.
5. Gate 3 spatial energy fractions (`slow_energy_frac`, `fast_energy_frac`) measure two-sided interface transmission and residual fast-side occupancy, not independent directional Snell-angle or separated Fresnel-reflection decompositions.
6. Any follow-up testing equilibrium-profile coarse-interface bond projection (`k_int * K_eq(r_fine) / K_eq(r_int)`) or matched-mask living-vs-frozen plasticity must be preregistered on fresh untouched sealed seeds (`MS-4` or `MS-3B`).
