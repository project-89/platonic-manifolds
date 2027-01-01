# Experiment NA-1 Pre-Run Independent Adversarial Review Record

This document preserves the pre-run independent adversarial review custody trail prior to locking the clean `PIN` commit and executing the sealed confirmatory suite.

## Independent Referee Sessions

- **Round 1 (Full Scientific Audit):** [NA-1 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A049c302e-9795-4d4f-b231-885609c6fe3a%3Adelegate-task%3Ana1-prerun-review-r1-astra) (`codex / gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only)
  - Reviewed 12-file bundle SHA-256: `033a37485f585021e18c65f6ee405ece679f32ad8a8c020454ccc1fd509dddef`
  - Disposition: `CHANGES REQUESTED` (`0 P0 / 7 P1 / 3 P2`)
- **Round 2 (Closure Verification):** [NA-1 Pre-Run Adversarial Review (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A2c6e8292-3bd6-41ca-bf47-33e31265d5e1%3Adelegate-task%3Ana1-prerun-review-r2-astra) (`codex / gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only)
  - Reviewed 12-file bundle SHA-256: `21a377d3030fde0a1c4c5b339bdc71359591aec66953ee64e1a3925055c1b46e`
  - Disposition: `10/10` Round 1 findings `CLOSED`; `0 P0 / 0 P2`, `1` wording-scope alignment item (`R2-P1-1` in `PROTOCOL.md` §6, zero code/physics/Lean/threshold changes needed).

## Closure Matrix

| Finding | Priority | Summary | Closure & Verification |
|---|---|---|---|
| `P1-1` | P1 | Pre-R1 `test_03` called `build_suite_worlds("sealed")` in memory; `run.py` had unused `allow_dirty_sealed` flag | **CLOSED (R2 verified).** Added metadata-only `get_suite_seed_schedule(split)`; `test_03` verifies `DEV`/`SEALED` disjointness without materializing sealed worlds; removed `allow_dirty_sealed`. |
| `P1-2` | P1 | Multi-hop & Gate 4A cross-factor queries contained fully observed paths (commuting lookup reached 86.61% on Gate 4A) | **CLOSED (R2 verified).** Required missing true-path hops on all strict `unseen_4hop` and Gate 2/3 balanced `noncomm_2hop` queries, and double-order missing hops on Gate 4A `g2_cross_factor`; both direct and commuting lookup score `0.0%` across `8/8` Gate 4A worlds. |
| `P1-3` | P1 | Gate 4A claimed direct-sum block-diagonal recovery despite nonzero `(R_1 - I)(R_2 - I)` norms on faithful representations | **CLOSED (R2 verified).** Scoped Theorem 8a as a sufficient direct-sum existence construction, narrowed Gate 4A claim to predictive zero-shot `G2` generalization, and logged both `cross_factor_commutator_norm` and `cross_block_defect_norm`. |
| `P1-4` | P1 | Gate 4B corruption levels used distinct base seeds/splits rather than paired within-world interventions | **CLOSED (R2 verified).** Implemented `make_nested_phase_boundary_worlds` sharing `base_world_seed`, holdout mask, blinding permutations, solver initialization, and nested outlier prefixes (`0, 17, 51, 153`) across all 4 levels of all 8 replicates; verified in `score.py`. |
| `P1-5` | P1 | Theorem 8b only proved `SO(3)` obstruction while protocol referenced `O(3)` and an unsupported 50% approximate-decoder ceiling | **CLOSED (R2 verified).** Proved full `O(3)` non-embeddability of `Q_8 = DicyclicGroup 2` in Lean 4 via odd-dimensional determinant twist (`0 sorry`, standard axioms only); removed unsupported decoder-ceiling claim. |
| `P1-6` | P1 | QR reflection check produced `det = +1`; permutation check exercised continuous-step helper only | **CLOSED (R2 verified).** Explicitly construct and assert both `det = +1` and `det = -1` (`<= 3.46e-14`); added matched-randomness full production solver permutation equivariance check (`<= 1.33e-14`) alongside continuous-step check (`<= 3.55e-15`). |
| `P1-7` | P1 | Corrupted edges were sampled across all `(x, g)` pairs, landing on held-out atomic keys | **CLOSED (R2 verified).** Restricted `_sample_corrupt_edges_on_observed_keys` strictly to observed clean keys; `test_03` verifies 100% disjointness across all clean + corrupt keys (`0/1,664` held-out atomic keys touched on `DEV`). |
| `P2-1` | P2 | `Frozen-MatchedMeanK` changed `inv_inertia` via `k_override` | **CLOSED (R2 verified).** Fixed `inv_inertia` to `cfg.K_init` across all iterative modes. |
| `P2-2` | P2 | Upkeep integral origin offset vs Foundation `clrCost`; Theorem 6 conditional scope wording | **CLOSED (R2 verified).** Documented exact per-edge constant offset (`0.8005147831014179` at `r_clr = 5.2`) and conditional alignment scope in code, proof docstrings, and `PROTOCOL.md`. |
| `P2-3` | P2 | Prospective evidence tier in `PROTOCOL.md`; destructive `rm -rf` in `REPLAY.md` | **CLOSED (R2 verified).** Updated `PROTOCOL.md` to prospective tier and `REPLAY.md` to fresh timestamped directories. |
| `R2-P1-1` | P1 (doc) | `PROTOCOL.md` §6 kill condition stated `> 0.0` direct lookup on "any strict held-out endpoint", whereas corrupted Gate 3 multi-hop lookup walks can accidentally reach the target via wrong edges (`0.01–0.02` on 2 DEV worlds without key leakage) | **CLOSED before PIN.** Aligned `PROTOCOL.md` §6 verbatim with §5's clean Gate 2 & Gate 4A lookup checks while retaining 100% observed-key disjointness across all clean and corrupted worlds. Zero code, physics, Lean, query, or threshold changes after R2. |

## Historical Custody Note (Pre-R1 Unit Test)

Prior to Round 1 review, `test_03` called `build_suite_worlds("sealed")` in memory solely to check seed-interval disjointness and uniqueness; **zero sealed worlds were ever solved, evaluated, or inspected for accuracy/outcomes**, and `build_suite_worlds("sealed")` was replaced with the metadata-only `get_suite_seed_schedule("sealed")` in Round 1 fixes (`P1-1`). Neither Round 1 nor Round 2 constructed, inspected, or solved any sealed world.
