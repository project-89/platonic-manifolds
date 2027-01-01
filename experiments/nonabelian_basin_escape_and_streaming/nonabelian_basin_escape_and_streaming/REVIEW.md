# Pre-Run Independent Adversarial Review Log — Experiment NA-2

**Independent Referee:** `codex / gpt-6.3-astra` (`reasoningEffort: xhigh`, strictly read-only, zero sealed materialization).  
**Final Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 0 P2`).  
**Locked 12-File Pre-Run Source Bundle SHA-256:** `97202634e09506ecad8b7aeb484954a3417156aea58f35546d1446aee7065707`  
**Locked Lean 4 Proof (`NonAbelianChiralUnknotting.lean`) SHA-256:** `1e8b005e5e233957e954c13df499d1d3b28eb707823e88d8dc22dd5f3af71b05`

---

## Verbatim Independent Review Threads

- **Round 1 (Full Scientific Pre-Run Audit):** [NA-2 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A177529d6-cf0f-457b-be13-86b96756816d%3Adelegate-task%3Ana2-prerun-review-r1-astra) — `CHANGES REQUESTED` (`0 P0 / 5 P1 / 4 P2`) on bundle `d33146c40cb89bdf033ac369cf62867995775224fa85aa58c57d6a7c8588de03`.
- **Round 2 (Verification of R1 Fixes):** [NA-2 Pre-Run Adversarial Review (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A00b2f1c7-8c99-4ba9-a615-9895ba13fc1e%3Adelegate-task%3Ana2-prerun-review-r2-astra) — `CHANGES REQUESTED` (`0 P0 / 1 P1 / 0 P2`; closed 8/9 R1 findings, uncovered 1 new causal-control defect `R2-01` in the newly added Gate 4 incoherent control) on bundle `2f83ecdac26b1d1b3cf964c199da3afe8c279bc227bcb4a1405897a64e17bca4`.
- **Round 3 (Narrow Final Verification of `R2-01`):** [NA-2 Pre-Run Adversarial Review (Round 3, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A66a794a2-ef05-4911-8ba2-4bc2ee963cc2%3Adelegate-task%3Ana2-prerun-review-r3-astra) — **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 0 P2`) on bundle `97202634e09506ecad8b7aeb484954a3417156aea58f35546d1446aee7065707`.

---

## Finding Closure Matrix

| ID | Round | Severity | Issue Summary | Resolution & Independent Verification | Status |
|---|---|---|---|---|---|
| R1-01 | R1 | P1 | Phase 1 solver projected onto `O(r+k)` instead of `SO(r+k)`. | Implemented exact Kabsch `SO(r+k)` projection (`_polar_so_procrustes`, `_polar_so_batch`) for Phase 1 of lifted non-Abelian arms (`phase1_max_so_det_err <= 1.18e-14`), gated in Gates 1–2 and `test_07`, and tightened `PROTOCOL.md` / `README.md` formal scope. | **Closed (R2)** |
| R1-02 | R1 | P1 | Batch controls confounded dimension, compactification, and two-phase schedule. | Added exact schedule-matched native control (`native_r_matched_sched`) and upgraded `stay_lifted` to the exact same two-phase schedule + Phase 1 `SO(r+k)` lift; Gate 2 Holm `F1_3`/`F1_4` test against `native_r_matched_sched` while keeping `native_r_na1` for NA-1 continuity. Disclosed frozen Phase 1 explicitly. | **Closed (R2)** |
| R1-03 | R1 | P1 | Abelian compactification split 2D Cartan rotation blocks. | Replaced per-axis variance sort with complete 2D Cartan block `(2b, 2b+1)` variance ranking plus trailing singleton retention; verified `0` split blocks and `< 4e-16` reprojection residual across all replicas and `test_07`. | **Closed (R2)** |
| R1-04 | R1 | P1 | Gate 4 cumulative streaming history overlapped some `law_new` keys/4-hop queries. | Explicitly distinguished law-local holdout vs cumulative history in `PROTOCOL.md` and metadata, enforced strict cumulative-history disjointness on all `800/800` Gate 4 `law_new` 4-hop queries across `A+B+C1+C2`, added `direct_lookup_cumulative == 0.0%` check and `test_02` guard. | **Closed (R2)** |
| R1-05 | R1 | P1 | Thermostat quiescence and shift discrimination were overclaimed. | Narrowed prose to empirical relative activation and coherent crystallization, logged ensemble and selected-replica thermostat diagnostics, and added equal-turnover `75%` incoherent control `C1_incoherent75` forked from exact end of `Phase B`. | **Closed (R3 via R2-01)** |
| R2-01 | R2 | P1 | Newly added `C1_incoherent75` sampled from old keys (allowing duplicate majority keys and mismatched Phase B retention). | Rebuilt `C1_incoherent75` directly from `law_new.obs_clean`'s exact `(x,g)` key roster with `0` duplicate majority keys, identical `old_linger` set, and exact Phase B recurring-triple retention (bit-identical `K_mem` inheritance across all `217/217` retained triples); verified in `test_08` and R3 independent balance table. | **Closed (R3)** |
| R1-06 | R1 | P2 | Perfect-replica threshold used `>= 0.99`. | Tightened to strict `100.0%` (`acc >= 1.0 - 1e-12`). | **Closed (R2)** |
| R1-07 | R1 | P2 | Gate 1 method roster and permutation witness budgets needed explicit disclosure. | Documented exact Gate 1 roster (`native_r_na1`, `native_r_matched_sched`, `living_kk_lift`) and witness budgets (`B=4, steps=120`; `B=4, ticks=2x90`) in `PROTOCOL.md`. | **Closed (R2)** |
| R1-08 | R1 | P2 | `T4` witness did not rerun compactification; `T6` tie subtracted a scalar from itself. | Upgraded `T4` to independently re-execute `compactify_lifted_state` (`3.20e-15` projector/Gram match) and `T6` to evaluate independently constructed old vs new 50/50 edge arrays (`0.0` diff). | **Closed (R2)** |
| R1-09 | R1 | P2 | `REPLAY.md` / `summary.json` lacked explicit Python/NumPy environment & canonical source digest. | Archived `environment` (`python_version`, `numpy_version`, `source_bundle_sha256` over canonical 12-file manifest) in `summary.json` and updated `REPLAY.md`. | **Closed (R2)** |

---

## Pre-PIN Development Verification Summary (`PRELIMINARY / EXPLORATORY`)

- Dual-mode Lean 4 (`-B -O` & `-B`, `-DwarningAsError=true`): `6/6` theorems verified, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only.
- Dual-mode Unit Tests (`-B -O` & `-B`): `8/8 PASS` (zero sealed world materialization).
- Dual-mode `DEV` Suite (`-B -O` & `-B`): `4/4` gates, `20/20` checks, `12/12` Holm–Bonferroni tests (`diff -rq` exit `0`, `0` workstation path leaks).
