# Experiment NA-1 Post-Run Independent Audit Record

This document records the cold-start independent post-run scientific audit of Experiment **NA-1 (`nonabelian_symmetry_composition`)**, executed strictly read-only against the immutable `PIN → ARCHIVE` custody chain.

## Independent Audit Session

- **Auditor:** [NA-1 Post-Run Independent Audit (Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Aa0d12535-bba9-48a8-a273-e3f5219400ed%3Adelegate-task%3Ana1-postrun-audit-astra) (`codex / gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only)
- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 3 P2`)
- **Experimental Verdict Confirmed:** **`overall_pass = false`** — honest partial pass (**3/4 gates**, **22/23 checks**, **10/12 Holm–Bonferroni comparisons**; Gates 1–3 PASS, Gate 4 FAIL due to `holm_family3_all_4_pass` from world `G4A_S_3xD_5_3`).

## Custody & Independent Verification Summary

| Audit Item | Independent Finding | Status |
|---|---|---|
| Git `HEAD` and parent (`ARCHIVE^ == PIN`) | `ARCHIVE = 98dba9cf...` parent equals `PIN = f98de0eb...` exactly | PASS |
| Archive isolation | Exactly 4 files added under `results/nonabelian_symmetry_composition/nonabelian_symmetry_composition/` | PASS |
| Experiment tree immutability | Identical Git tree `59b7297538e03c97c2aec579de2c5c32e28440df` at `PIN` and `ARCHIVE` | PASS |
| 13-file `PIN` bundle SHA-256 | Reproduced `cece09637ff378c1498bbd29406bdfd5f794a97e2f81ef011da3b98b035da752` | PASS |
| Git cleanliness | Both worktree and `foundation` clean; archived `summary.json` records `PIN` and `git_dirty = false` | PASS |
| Workstation path hygiene | Zero absolute workstation path leaks across `experiments/` and `results/` | PASS |
| `R2-P1-1` protocol §6 closure | Corrected §6 present at `PIN` and aligned with §5 | PASS with qualification (`P2-1`) |
| Lean 4 formal proof (`-B -O` & `-B`) | 8 declarations, `0 sorry`, standard axioms only (`[propext, Classical.choice, Quot.sound]`) | PASS |
| Unit tests (`-B -O` & `-B`) | 6/6 passed in both modes | PASS |
| SHA-256 sidecars & archive verifier | All 3 payloads verified in `ARCHIVE` and both replay directories (`-B -O` & `-B`) | PASS |
| Numerical arrays | All 56 arrays finite and independently reproduced | PASS |
| Independent full sealed replay | All 60 sealed worlds re-solved in memory; `per_world.jsonl` and `raw_arrays.npz` reproduced byte-for-byte | PASS |
| Independent statistics & Holm tests | All 51 metric fields, 23 checks, 12 exact 256-configuration paired sign tests, step-down Holm adjustments, and 4 gate verdicts reproduced exactly | PASS |
| Split confinement & leakage | 60 sealed evaluation seeds (`7,200,100–7,200,573`), 0 DEV overlap, **0/1,664** held-out atomic keys touched by clean or corrupt observations, 6,000/6,000 strict 4-hop paths contain missing true hops, 632/632 double-order-unseen Gate 4A cross-factor queries, 8/8 nested Gate 4B replicates (`0, 17, 51, 153`) | PASS |

## Non-Blocking Audit Qualifications (`P2`)

1. **`P2-1` — Historical R2 12-file snapshot outside Git history:** The pinned `PROTOCOL.md` §6 contains the `R2-P1-1` alignment and `REVIEW.md` documents its pre-`PIN` closure, while the unpinned intermediate R2 12-file snapshot (`21a377d3030fde0a1c4c5b339bdc71359591aec66953ee64e1a3925055c1b46e`) is absent from Git history and therefore not independently reconstructible from Git alone. `PIN → ARCHIVE` immutability is fully verified.
2. **`P2-2` — Replay provenance metadata & NumPy ZIP serialization qualification:** Replaying from `ARCHIVE` (rather than `PIN`) produces byte-identical `per_world.jsonl` and `raw_arrays.npz` payloads while recording `ARCHIVE` instead of `PIN` in the `git_head` field of `summary.json` (and its dependent checksum in `receipts.sha256`). Thus `REPLAY.md`'s unconditional six-diff check applies when replaying from `PIN`, whereas replaying from `ARCHIVE` matches `per_world.jsonl` and `raw_arrays.npz` identically and differs solely on `summary.json`'s `git_head` field. Under Python 3.11.2 / NumPy 2.3.5, both payload digests reproduced byte-for-byte; under Python 3.11.6 / NumPy 2.3.4, `per_world.jsonl` reproduced identically and all array values matched identically while ZIP header encoding yielded an alternate `.npz` digest attributable strictly to serialization.
3. **`P2-3` — Numerical & mechanistic precision:** Among the seven fully successful Gate 4A worlds, the maximum cross-factor commutator norm was `0.005064635985636397` (`G4A_D_4xD_5_6`), which must be reported as `≤ 0.0051` (or `≈ 0.005`) rather than literally `≤ 0.005`. On `G4A_S_3xD_5_3`, substantial cross-factor noncommutation (`2.7236886031373806`) is directly measured, whereas glassy basin trapping remains a hypothesis requiring trajectory-level follow-up evidence.

## Verbatim Scientific Guardrails

The following six auditor-issued guardrails are preserved verbatim and govern all summaries, tables, and derivative documents citing NA-1:

> **MEASURED (Audited) — Honest partial pass.** NA-1 passed Gates 1–3 and failed Gate 4. The sealed overall verdict is FAIL, with 3/4 gates, 22/23 checks and 10/12 Holm-adjusted comparisons passing. The two failed comparisons remain binding.

> **PROVEN (Lean 4).** The eight companion theorems establish exact mathematical statements under their stated premises. They do not establish convergence of the production solver, empirical discovery from sparse observations, or universal decoding accuracy. The Q₈ obstruction excludes exact injective homomorphisms into O(3), without imposing a universal approximate-decoding ceiling.

> **MEASURED (Audited).** Living CliffordCLR adaptation outperformed both preregistered frozen controls under the tested contradictory-outlier intervention. The measured selective weakening supports the proposed mechanism within these worlds. Universal necessity of adaptive couplings remains open.

> **MEASURED (Audited).** Seven of eight structured product worlds achieved perfect quadrant and cross-factor prediction. The remaining world exhibited substantial cross-factor noncommutation and failed both comparisons against the Abelian control. Predictive success does not establish strict block-diagonal representation recovery. Glassy trapping remains a hypothesis.

> **MEASURED (Audited).** The nested corruption sweep demonstrates a strong within-world breakdown between the tested corruption levels. Its discrete sampling does not establish an exact critical point or thermodynamic phase transition.

> All sealed held-out atomic keys were disjoint from clean and corrupted observations. Zero direct and commuting lookup accuracy applies to the preregistered clean endpoints. Corrupted multi-hop walks can reach correct targets accidentally.

## Verified Custody Digests

| Artifact | Verified Revision / SHA-256 Digest |
|---|---|
| `PIN` commit | `f98de0ebfe613c1ad1e7a3e8e3be43ceb7c0e530` |
| `ARCHIVE` commit | `98dba9cfb062cb4eefc2296524053074e27d343a` |
| `foundation` `HEAD` | `b5d0645fa146666262895abf2bdd6e75393bb15d` |
| Lean toolchain / Mathlib | `leanprover/lean4:v4.31.0-rc1` / `d568c8c09630de097a046763c17b9ea99f95f950` |
| 13-file `PIN` bundle SHA-256 | `cece09637ff378c1498bbd29406bdfd5f794a97e2f81ef011da3b98b035da752` |
| `NonAbelianSymmetryComposition.lean` | `35c6d573c28ad42d6101e3389882cbb9ebf0ac9e0dca51d425af3973b60f7353` |
| `results/.../per_world.jsonl` | `55e63641d3628b4558a6052c6160748a6d47b787f7c89fac08e3ea0ffd68d9d3` |
| `results/.../raw_arrays.npz` | `35a1741d90ed93938162eabceff4572ef4945c06536aa5dbfe82201f36eaa1e9` |
| `results/.../summary.json` | `45c8c97cb59d350095b3ba56608d64d48799c3363a2a5f01f269aee4e1f1960a` |
| `results/.../receipts.sha256` | `f9d52dab70f280b0d33e8ef5863d3e6078eb36f0fd2fea05e91f3c756bbb4ae2` |
| Replay (`-B -O` & `-B` from `ARCHIVE`) `summary.json` | `db60b72ee3a5ea25eb7a6a2f943c709273ae5c5d7d34811c22dc7def0ab98569` |
| Replay (`-B -O` & `-B` from `ARCHIVE`) `receipts.sha256` | `c58a0f5f718ee44eafab727bfda9f0265521a536b38aa7a61e3e8435b5528e5f` |
