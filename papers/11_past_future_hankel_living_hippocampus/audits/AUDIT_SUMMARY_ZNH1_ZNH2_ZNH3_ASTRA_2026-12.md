# Author-Compiled Pre-Lock Code Audit Process Log (ZN-H1, ZN-H2, ZN-H3)

> **Provenance & Evidence Tier Notice:** This file is an **author-compiled process summary** of pre-lock code-review rounds conducted with Codex GPT-6.3 Astra (`reasoningEffort=high`) prior to locking each experiment commit. Because the original historical pre-lock review transcripts are not bundled verbatim here, all ten committed empirical receipts and Paper 11 preserve their receipt-declared epistemic tier **`PRELIMINARY / EXPLORATORY`** rather than promoting them to `MEASURED (Audited)`. For the **verbatim** independent Paper 11 manuscript, Lean, and receipt-verification audits, see [`AUDIT_PAPER11_R1_ASTRA_2026-12-23.md`](AUDIT_PAPER11_R1_ASTRA_2026-12-23.md).

## 1. ZN-H1 & ZN-H2 Audit Trail (Base `13f3ced5` -> Source Lock `498f5eac`)

- **Round 1 Verdict:** `NO-GO` (`2 P0`, `6 P1`, `2 P2`) — genuine reachable causal/control defects caught before any GPU or live-LLM run:
  - `P0-1`: Relation-specific few-shot prompt prefixes leaked the branch identity before `{subject}` -> **Closed** via byte-identical `SHARED_PROMPT_PREFIX` through `{subject}` across all 4 branches (verified programmatically at token-ID level across all 5 architectures and exact `0.0` hidden-state diff live).
  - `P0-2`: Held-out `continent` leaked into donor core -> **Closed** via `donor_continent_excluded=True` (`DONOR_EXPLICIT_RELATIONS = ("language", "currency")` + structural tags, train-only rank-25 Schmidt basis).
  - `P1-1`: Ad-hoc counterfactual clamp & missing direct-static / full-entity-swap controls -> **Closed** via supercritical `CliffordCLR` (`r_coord=3.0`, `28` ticks converging to `k_new/k* = 0.9953`) contrasted directly against `direct_static_replacement`, `full_entity_swap`, `frozen`, and `haar_random`.
  - `P1-2`: Tautological commutation under `R_wrong` & seen queries -> **Closed** via 4 strictly unseen query prefixes (`0` update-stream occurrences) and explicit Donor-readout transplant into an untouched Recipient (`max_tvd = 9.54e-16` exact vs `0.3988` wrong rotation).
  - `P1-3`: Intertwining solver omitted transpose block & over-generalized 1-op claim -> **Closed** via `include_transpose=True` (`A_a^T R = R B_a^T`) and explicit `single_symmetric_operator_commutant_control` (`err = 1.095`).
  - `P1-4`: `CROSS_LANG_PAIRS` contained English-English pairs & base-independent dry-run -> **Closed** via fail-closed 1-to-1 English vs non-English matching and `lam_base=0.15` base carryover.
  - `P1-5`: First-token-only scoring, substring alias matching (`European Union` -> `euro`), unpaired flip metric -> **Closed** via exact full multi-token continuation scoring, bounded regex `(?<!\w)...(?!\w)`, and paired `orig_correct -> cf_hit` reporting.
  - `P1-6`: WPMI predicted `RESET`, omitted empirical Hankel rank and fixed-`k` ablation -> **Closed** via phase-aware WPMI control, empirical rank `[16, 16]`, and explicit `fixed_k_clr` ablation.
  - `P2-1 / P2-2`: `lut` sizing from train-only max & fail-closed train-only centroid quantizer -> **Closed**.
- **Round 2 Verdict:** **`GO` (`0 P0`, `0 P1`, all 10 R1 findings closed)**. Independently verified `6/6` pytest, exact sign-flip/Holm statistics, zero access to sealed Non-Wiki test members, and bit-exact `-IB == -IBO` receipts (`bef601d5...` and `eb0313b0...`).

## 2. ZN-H3 Living External Hippocampus Audit Trail (Base `abef3082` -> Source Lock `6c4f0f3f`)

- **Round 1 Verdict:** `NO-GO` (`0 P0`, `2 P1`, `5 P2`):
  - `P1-1`: Country-pooled aliases allowed bilingual countries (Canada, Ireland, Kenya) to credit `"French"`/`"Irish"` for `"english"` and `"English"` for `"swahili"` -> **Closed** via strictly value-specific `VALUE_SEMANTIC_ALIASES` (54 aliases across 17 languages & 18 currencies, zero cross-value matches) plus regression unit tests.
  - `P1-2`: Live acceptance gate allowed `max_subject_prefix_causal_invariance_diff <= 1e-3` instead of exact `== 0.0` -> **Closed** (`== 0.0` enforced fail-closed).
  - `P2` upgrades: Expanded from 6 scenarios (Portugal repeated) to **8 strictly distinct held-out test countries** (`4` language + `4` currency, uniqueness enforced fail-closed -> `2^8 = 256` exact sign-flip resolution, min `p_holm = 6/256 = 0.02344 < 0.05`); refined asymptotic Euler decay and complete seeded-controller attribution wording; strengthened burst-immunity unit test so both `direct_overwrite` and `argmax_ema` flip while `living_clr` stays locked.
- **Round 2 Verdict:** **`GO` (`0 P0`, `0 P1`, both R1 P1 blockers closed)**. Exhaustively verified all 54 semantic aliases, exact `0.0` gate enforcement, `11/11` pytest, 16-world dry-run `-IB == -IBO` parity (`70cc438e...`), `0.0` anchor drift, and locked bundle SHA-256 `8208dfe8e820e0871d186c8cecbade58ac2d7b91c8f6cbd31fed63f69a0c346c`.

## 3. Foundation Lean 4 Formal Proof Audit Trail (`foundation` `main` @ `ed27b49b3`)

- `Foundation/Rung0_Substrate/HankelRealizationEntanglement.lean` (14 Rung-0 theorems, `0 sorry`, `0` custom axioms): independent cold-start **Codex GPT-6.3 Astra R2 PASS (`0 P0 / 0 P1 / 0 P2`)**.
- `Foundation/Rung0_Substrate/LivingLatticeArbitrationAndReciprocalFeedback.lean` (7 Rung-0 theorems, `0 sorry`, `0` custom axioms): independent cold-start **Codex GPT-6.3 Astra R1 PASS**.
