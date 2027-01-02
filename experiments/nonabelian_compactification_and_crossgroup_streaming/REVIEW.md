# Pre-Run Independent Adversarial Review Record — Experiment NA-3

All pre-run adversarial reviews were conducted strictly read-only on `codex / gpt-6.3-astra` (`reasoningEffort: xhigh`) prior to locking `PIN` and without materializing or inspecting any `SEALED` seed (`[9,200,000, 9,300,000)`).

## Verbatim Review Threads

- **Round 1 (`CHANGES REQUESTED` — `0 P0 / 4 P1 / 3 P2`):** [NA-3 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A66a794a2-ef05-4911-8ba2-4bc2ee963cc2%3Adelegate-task%3Ana3-prerun-review-r1-astra)
- **Round 2 (`CHANGES REQUESTED` — `0 P0 / 1 P1 / 2 P2`, new reachable causal defect on right-translation null relabeling):** [NA-3 Pre-Run Adversarial Review (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A66a794a2-ef05-4911-8ba2-4bc2ee963cc2%3Adelegate-task%3Ana3-prerun-review-r2-astra)
- **Round 3 (`APPROVED FOR PIN` — `0 P0 / 0 P1 / 0 P2`):** [NA-3 Pre-Run Adversarial Review (Round 3, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A66a794a2-ef05-4911-8ba2-4bc2ee963cc2%3Adelegate-task%3Ana3-prerun-review-r3-astra)

## Finding Closure Matrix

| ID | Round | Severity | Summary | Resolution & Verification |
|---|---|---|---|---|
| `R1-P1-1` | R1 | `P1` | Gate 2 omitted `stay_lifted` atomic accuracy `>= 0.90` check | Added `float(np.mean(g2_stay_atom)) >= 0.90` in `score.py` (closed in R2). |
| `R1-P1-2` | R1 | `P1` | Gate 4 `B1` preservation wording (`mean` vs `8/8` per-world) | Clarified explicit `mean F1 >= 0.80` (with individual failures reported) + per-world `K_ratio >= 2.0` on `8/8` in `PROTOCOL.md` & `score.py` (closed in R2). |
| `R1-P1-3` | R1 | `P1` | Gate 4 `B1` & Gate 5 `C1_incoherent75` masks flagged valid recurring observations as poison | Separated actual incorrect targets from retained recurring observations in `worlds.py`, recorded realized fractions in metadata & `PROTOCOL.md`, enforced in `test_07`/`test_08` (closed in R2/R3). |
| `R1-P1-4` | R1 | `P1` | Gate 2 varied orientation (`SO(r+k)` vs `O(r)`) alongside dimensionality | Added orientation-matched `native_so_matched_sched` (`SO(r)` Phase 1) to `physics.py`, `run.py`, `score.py`, `PROTOCOL.md`; both expanded arms exceed `>= 1.8x` native `O(r)` AND `SO(r)` (`8/8` wins each on DEV; closed in R2). |
| `R1-P2-1` | R1 | `P2` | Gate 4 `frozen_matched_k` altered Phase-A pre-B1 state | Forked `frozen_matched_k` directly from `living_thermo`'s exact end-of-Phase-A crystal in `run.py`, freezing uniform `K_mean` strictly during `B1`/`B2` (closed in R2). |
| `R1-P2-2` | R1 | `P2` | Lean Theorem 2 low-tail-energy premise vs high-corruption Gate 3 recovery | Clarified exact scope distinction in `physics.py` and `PROTOCOL.md` (closed in R2/R3). |
| `R1-P2-3` | R1 | `P2` | Numerical witnesses T1/T4/T6 independence & exact `c1 = 1` premise | Updated T1 (`P_clean` matrix & block orthogonality), T4 (`c1 = 1.0`), and T6 (independent per-edge capital arrays) in `run.py` (closed in R2). |
| `R2-P1` | R2 | `P1` | Right-translation derangement on `S_3` left Gate 4 action table unchanged (`seed=9110032` produced `0` corrupt targets & `NaN`) | Deterministically rejected null Factor-2 relabelings (`n_changed_f2 >= max(1, (N * f2.M) // 4)`), required changed observed split and non-empty corruption mask in `worlds.py`, added `test_10` regression test and warnings-as-errors production check on `9110032` while preserving `8/8` scheduled DEV worlds identically (closed in R3). |
| `R2-P2-1` | R2 | `P2` | Strengthen recurring-triple set equality, bidirectional Gate 5 fresh-flag check, and explicit `c1_incoh_fresh_corrupt_frac` | Added exact set equality & `iff` checks in `test_07`/`test_08` and explicit fraction in `worlds.py` & `PROTOCOL.md` (closed in R3). |
| `R2-P2-2` | R2 | `P2` | Distinguish Theorem 2 unconditional Rayleigh separation from vanishing-cross-covariance eigenvector localization | Clarified explicitly in `PROTOCOL.md` (closed in R3). |

## Locked Pre-Run Manifest Digests

- **Canonical 12-file `source_bundle_sha256`:** `0ad4ce7d3421d0e219a8dc0d523af9423fac7721c55cc777c5724200580147ad`
- **`NonAbelianCompactificationAndCrossGroup.lean` SHA-256:** `c9b0e562e3a040aa36cdb8845fb1a647d74be38c0d002b2138c6a10c3eb65a8d`
- **`receipt.json` SHA-256:** `928899929869fa8b3857b1240c9e41ae95fa9d12462391264e59f7bfa07263be`
- **Dual-mode Lean 4 check:** `VERIFIED 6 declarations, 0 sorry, standard axioms only`
- **Dual-mode unit tests (`-B -O` & `-B`):** `10/10 PASS` (zero `SEALED` materialization)
- **Workstation absolute-path leaks:** `0`
