# Experiment R-J4 — The Memorization Horizon of Prime Geometry Across Six Frozen Language Models

> **No Neural Networks Trained · All Physics, Math & Geometry · Zero Probes, Zero Weight Updates.**
> **Evidence Tier:** `PROVEN (Lean 4)` (10 idealized declarations, `0 sorry`) + `MEASURED (Audited)` (`29/31` checks, `2/4` strict gates, `overall_pass = False`, literal regime `MIXED_OR_INCONCLUSIVE`)

Experiment **R-J4** probes the central question left open by `R-J2` and `R-J3`: whether the strong three-digit prime separation found inside several frozen 7B–9B base language models (`Falcon3-7B-Base`, `Qwen2.5-7B`, `Llama-3.1-8B`) reflects a **scale-general small-divisor computation** or a **finite range limit** as integer magnitude grows from 3 through 6 digits (`N = 2,097`, zero weight updates, zero trained probes).

## Confirmatory Verdict & Custody

- **Pre-Run Review:** Codex (`gpt-6.3-astra`) R1–R3 — **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 0 P2`, [`REVIEW.md`](REVIEW.md))
- **Locked `PIN` Commit:** `c2075d5eccae63cb84217ac189b0ba4132ad8328` (`15`-file `pre_run_bundle_sha256 = d9234a03688a79cce4d6ccf7c7ffa4e17120824674449cb026041685595ad10c`)
- **Immutable `ARCHIVE` Commit:** `751b471c6176335e542a3a9e2839211c2f2968ca` (`ARCHIVE^ == PIN`, `5/5` `receipts.sha256` `OK`, `dataset_sha256 = 4ae3a00ee2d3cfc5246856841d2ee52c75654dfccbeeff83ec63c7d0fc634fe7`)
- **Strict `-B -O --verify-replay`:** **`100% BIT-EXACT`** (`1070.57 s` author replay; `1001.35 s` independent auditor replay)
- **Independent Cold Post-Run Audit:** Claude Opus 5.6 — **`AUDIT PASSED WITH GUARDRAILS`** (`P0 = 0 · P1 = 1 interpretive only · P2 = 8`, [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md))
- **Visual Comparison Dashboard:** [`results/geometry_of_number/llm_prime_horizon/comparison.html`](../../../results/geometry_of_number/llm_prime_horizon/comparison.html)

## Literal 4-Gate Outcome (`29/31` Checks · `2/4` Gates · `MIXED_OR_INCONCLUSIVE`)

| Gate | Status | Result Summary |
|---|---|---|
| **Gate 1 — Custody, Lean 4, Calibration, Balance & Oracles** | **`13/13 PASS`** | Lean `10/10` (`0 sorry`), `0` DEV leaks & `0` co-divisible `C_small`, `6/6` models/tokenizers uniform, `mod 4 == 1` annihilated (`< 2.1e-15`), narrow-bin balance `0.484–0.529`, `4/4` digit-by-digit L0 annihilated, Freedman–Lane identity error `<= 1.11e-16`, `B = 2000` Gaussian `0/6` false positives, exact analytical oracle match, `0.0` train-only leak. |
| **Gate 2 — Range Limit & `D = 5, 6` Equivalence** | **`5/6 FAIL`** | **Sharp within-`D = 4` cliff** on both two-modality models: `Falcon3` (`Q1 → Q4`: `0.9718 → 0.5174` geo, `Δ = +0.4544`, `p_holm6 = 3.3e-13`; `0.9523 → 0.5929` logit, `Δ = +0.3594`, `p_holm6 = 1.9e-8`) and `Qwen2.5` (`0.9440 → 0.4861` geo, `Δ = +0.4579`, `p_holm6 = 2.0e-12`; `0.8589 → 0.5545` logit, `Δ = +0.3045`, `p_holm6 = 6.3e-5`). **`0/6` survivors at `D = 5, 6`** with all one-sided 95% DeLong upper bounds `< 0.65` (`max = 0.5848` geo / `0.5820` logit). **1 miss:** `g2_d3_both_modalities_replicate_ge3_models` (`2/6` two-modality `D = 3` models vs `>= 3` required; `Llama-3.1` hit `0.8344` geo but `0.5841` logit, with raw L0 token AUROC `0.750`). |
| **Gate 3 — Sieve vs. Lookup Dissociation** | **`8/8 PASS`** | `0/18` `(model, scale)` cells cleared `C_hard vs C_small` (geo or logit); `0/18` cells per modulus (`mod 7, 11, 13`) cleared composites-only `+0.05` floor (`Falcon3 D = 4 mod 11` retained a sub-threshold `+0.0296`, `p_holm18 = 0.0090`); single qualifying model `Falcon3` passed narrow-bin `D = 4 Q2` lookup symmetry on both geo (`P/sm 0.8498, P/hd 0.8205, hd/sm 0.5684`) and logit (`0.8160, 0.7828, 0.5783`); `Qwen2.5` passed `D = 3 mod 7` anchor (`+0.1198, p_holm6 = 0.0030`). |
| **Gate 4 — Out-of-Horizon Famous Primes & Cross-Model Residual Structure** | **`3/4 FAIL`** | **1 miss:** `g4_d56_famous_specific_paired_memory_ge2` (`0/6` models cleared Holm-6 `<= 0.01` on `26` sieve-neutral `P_famous vs C_famous_near` pairs; low power for moderate effects; descriptive raw-logit `C_near vs C_obscure` halo appeared in `OLMo-2 0.8348`, `Llama-3.1 0.6928`, `Qwen2.5 0.6863`, weakening under leading-digit + landmark clustering). **`15/15` cross-model pairs** remained aligned across `D = 3..6` (`Q_surf: 0.326, 0.291, 0.311, 0.339`; `Q_surf + lead2: 0.272, 0.296, 0.338`) — non-primality shared residual structure that persists unchanged when prime/divisor labels are removed. |

## Six-Model Scale & Quartile Summary

| Model (Tokenizer) | `D = 3` Geo / Logit | `D = 4` Geo `Q1 → Q2 → Q3 → Q4` | `D = 4` Cliff Geo / Logit | `D = 5` Geo / Logit | `D = 6` Geo / Logit | `D = 5,6` Famous Pair Logit / Geo |
|---|---:|---|---:|---:|---:|---:|
| **Falcon3-7B** (digit) | `.984` / `.995` | `.972 → .850 → .649 → .517` | `+.454` / `+.359` | `.486` / `.493` | `.482` / `.510` | `.654` / `.500` |
| **Qwen2.5-7B** (digit) | `.972` / `.977` | `.944 → .580 → .529 → .486` | `+.458` / `+.305` | `.522` / `.462` | `.527` / `.499` | `.635` / `.538` |
| **Llama-3.1-8B** (3-chunk) | `.834` / `.584` | `.711 → .563 → .468 → .559` | `+.153` / `+.019` | `.500` / `.504` | `.491` / `.508` | `.615` / `.692` |
| **OLMo-2-7B** (3-chunk) | `.567` / `.599` | `.442 → .451 → .509 → .448` | `−.006` / `−.117` | `.510` / `.481` | `.528` / `.534` | `.500` / `.615` |
| **Gemma-2-9B** (digit) | `.564` / `.509` | `.634 → .581 → .471 → .525` | `+.109` / `−.150` | `.435` / `.502` | `.481` / `.489` | `.538` / `.500` |
| **Mistral-7B-v0.3** (digit) | `.400` / `.512` | `.458 → .502 → .389 → .467` | `−.010` / `+.121` | `.491` / `.507` | `.537` / `.519` | `.481` / `.462` |

## Key Scope Guardrails (Full Verbatim List in [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md))

- **Range limit established, mechanism not uniquely proved:** R-J4 establishes a sharp within-four-digit decline on both capable base models (`Falcon3`, `Qwen2.5`, confirmed by within-quartile refits) and detects no scale-general small-divisor sieve, without proving training-corpus memorization (corpus frequency was not measured, `Q2` lookup symmetry rests on `Falcon3` alone, and range-limited computation is not excluded).
- **Honest boundaries:** Literal label is `MIXED_OR_INCONCLUSIVE` (`MEMORIZATION_HORIZON_SUPPORTED` not awarded); `Falcon3` retains a small sub-threshold `D = 4 mod 11` clustering (`+0.030`); `0/6` `D = 5, 6` famous-prime survival is low-power ("not detected", not "absent"); `15/15` cross-model `Q_surf + lead2` alignment is shared non-primality residual structure, not prime geometry; results apply strictly to single-forward-pass frozen 7B–9B base models without scratchpads or chain-of-thought. Zero claim toward PNT, $\zeta(s)$, or the Riemann Hypothesis.

## Bundle Contents

- [`PROTOCOL.md`](PROTOCOL.md) · [`REPLAY.md`](REPLAY.md) · [`REVIEW.md`](REVIEW.md) · [`POST_RUN_REVIEW.md`](POST_RUN_REVIEW.md)
- [`dataset.py`](dataset.py) · [`extract.py`](extract.py) · [`analysis.py`](analysis.py) · [`score.py`](score.py) · [`run.py`](run.py) · [`test_llm_prime_horizon.py`](test_llm_prime_horizon.py)
- [`../llm_prime_horizon_proof/PlatonicPrimeHorizon.lean`](../llm_prime_horizon_proof/PlatonicPrimeHorizon.lean) (10 declarations, `0 sorry`, standard axioms only)
- [`../../../results/geometry_of_number/llm_prime_horizon/`](../../../results/geometry_of_number/llm_prime_horizon/) (`manifest.json`, `raw_arrays.npz`, `raw_results.json`, `summary.json`, `verdict.json`, `receipts.sha256`, `comparison.html`)
