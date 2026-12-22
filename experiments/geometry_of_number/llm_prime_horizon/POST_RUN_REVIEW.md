# Experiment R-J4 — Independent Post-Run Audit & Review

- **Auditor:** Claude Opus 5.6 (independent, cold-start, strictly read-only post-run audit)
- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS`**
- **Finding Tally:** **`P0 = 0 · P1 = 1 (interpretive only) · P2 = 8`** (no rerun or change to locked code required)
- **Evidence Tier:** `PROVEN (Lean 4)` (10 idealized oracle/algebra/projection declarations) + `MEASURED (Audited)` (archived 6-model empirical run; literal verdict `29/31` checks, `2/4` gates, `overall_pass = False`, `MIXED_OR_INCONCLUSIVE`)

---

## 1. Plain-English Audit Summary

Some frozen language models can tell three-digit primes from similar-looking composites. Experiment **R-J4** asked whether they work this out via a general divisibility rule (such as checking small prime divisors) or whether the capability fades as numbers grow larger—even inside numbers of the exact same digit length.

The archived outcome is honestly mixed (`29/31` checks, `2/4` full gates, `overall_pass = False`, `MIXED_OR_INCONCLUSIVE`). Every custody record is intact, the formal Lean proofs and offline tests pass cleanly, an independent clean-room re-scorer matches every single check and summary field with zero deviation, and a fresh `-B -O` replay reproduces every artifact bit-for-bit.

The two models that showed strong prime separation in both internal geometry and yes/no answers (`Falcon3-7B-Base` and `Qwen2.5-7B`) both exhibited a sharp decline right inside four-digit numbers—strong on small four-digit integers and near guessing by the upper end of four digits—and refitting the measurement directly inside each size band reproduced the same cliff. On obscure five- and six-digit numbers, no model showed any detectable primality signal. Yet the audit imposes one essential interpretive guardrail (`P1-1`): while R-J4 decisively establishes a **finite range limit** and detects **no scale-general small-divisor sieve**, it does **not** prove pure training-corpus memorization as the unique mechanism (corpus frequencies were not directly measured, lookup symmetry rests on a single qualifying model in one quartile, and a range-limited computation cannot be ruled out from these measurements alone).

---

## 2. Custody, Formal Verification & Independent Replay

| Audit Check | Independent Verification Result |
|---|---|
| Git custody (`ARCHIVE^ == PIN`) | `PASS` — `PIN = c2075d5eccae63cb84217ac189b0ba4132ad8328`, `ARCHIVE = 751b471c6176335e542a3a9e2839211c2f2968ca`; `git diff PIN..ARCHIVE` touches only the 6 files in `results/geometry_of_number/llm_prime_horizon/`. |
| Working tree hygiene | `PASS` — clean before and after audit; `0` workstation path leaks across experiment, proof, results, and dependency files. |
| Archive checksums (`receipts.sha256`) | `PASS` — `5/5 OK` (`manifest.json`, `raw_arrays.npz`, `raw_results.json`, `summary.json`, `verdict.json`). |
| Locked bundle digest (`15/15` files) | `PASS` — exact SHA-256 `d9234a03688a79cce4d6ccf7c7ffa4e17120824674449cb026041685595ad10c`. |
| Deterministic dataset (`N = 2,097`) | `PASS` — regenerated `4ae3a00ee2d3cfc5246856841d2ee52c75654dfccbeeff83ec63c7d0fc634fe7`; `0` label errors by independent sieve; `0` DEV overlap on all `D = 4, 5, 6` and famous items (and `0` overlap with both cached DEV scout files). |
| Raw extraction custody (`6/6` `.npz`) | `PASS` — all 6 SHA-256 digests, pinned HF revisions, and token-length uniformity checks pass; all 6 `.npz` files timestamped after `PIN`. |
| Lean 4 formal packet (`PlatonicPrimeHorizon.lean`) | `PASS` — `10` declarations, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, under both `-B` and `-B -O` (SHA-256 `eaf22305ee050beebc8e543ed10f3253d73bc18f402bb436ef4dd191533e45f7`, Foundation pin `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`). |
| Offline unit tests (`test_llm_prime_horizon.py`) | `PASS` — `9/9` under both `-B` and `-B -O`. |
| Full `-B -O --verify-replay` | `PASS` — `100%` bit-exact (`1001.35 s` independent audit replay; `1070.57 s` author replay). Covers analysis & scoring from cached `.npz` files (not re-extraction from model weights). |
| Clean-room re-scorer | `PASS` — `31/31` checks, all 4 gates, `overall_pass = False`, `diagnostic_regime = MIXED_OR_INCONCLUSIVE`, highlights, `summary.json`, and Holm-adjusted p-values match with `0` deviation. |

---

## 3. Direct Raw `.npz` Spot-Checks & Auditor Robustness Probes

All AUROCs and cross-model cosines recomputed directly from cached raw `.npz` activations match archived `raw_results.json` to floating-point precision under the locked convention:

| Metric | Falcon3-7B | Qwen2.5-7B | Llama-3.1-8B | OLMo-2-7B |
|---|---:|---:|---:|---:|
| `D = 3` geometry / logit | `.984` / `.995` | `.972` / `.977` | `.834` / `.584` | `.567` / `.599` |
| `D = 4` geometry `Q1 → Q4` | `.972 .850 .649 .517` | `.944 .580 .529 .486` | `.711 .563 .468 .559` | `.442 .451 .509 .447` |
| `D = 4` logit `Q1 → Q4` | `.952 .816 .620 .593` | `.859 .619 .487 .554` | `.497 .498 .503 .477` | `.454 .567 .548 .571` |
| Within-`D = 4` cliff (geo / logit) | `+.454` / `+.359` | `+.458` / `+.305` | `+.153` / `+.019` | `−.006` / `−.117` |
| `D = 4 Q2` geo: `P–sm`, `P–hd`, `hd–sm` | `.850 .820 .568` | `.580 .642 .465` | `.563 .489 .575` | `.451 .425 .512` |
| `D = 5` geometry / logit | `.486` / `.493` | `.522` / `.462` | `.500` / `.504` | `.510` / `.481` |
| `D = 6` geometry / logit | `.482` / `.510` | `.527` / `.499` | `.491` / `.508` | `.528` / `.534` |
| `D = 5,6` famous pair win (logit / geo) | `.654` / `.500` | `.635` / `.538` | `.615` / `.692` | `.500` / `.615` |
| `D = 5,6` famous vs obscure (logit) | `.626` | `.762` | `.765` | `.829` |
| `D = 5,6` neighbor vs obscure (logit) | `.484` | `.686` | `.693` | `.835` |

**Independent auditor robustness probes (`PRELIMINARY / EXPLORATORY`):**
- **Within-quartile refit confirms the `D = 4` cliff is not axis staleness:** Refitting the centroid axis directly inside each quartile reproduces the same decline (`Falcon3: .966 → .366`, `Qwen2.5: .969 → .431`). Removing `Q_surf` from logits also preserves the cliff (`Falcon3: .961 → .543`, `Qwen2.5: .838 → .570`).
- **Out-of-horizon collapse across all depths:** Across every archived `D = 5, 6` endpoint, the highest one-sided 95% DeLong upper bound is `0.611` (`< 0.65`) and the highest AUROC at any depth is `0.586`.
- **Cross-model shared residual structure is not prime geometry:** On an exploratory alternative train/test split, removing prime and divisor labels leaves `15/15` cross-model `Q_surf + lead2` alignment virtually unchanged (`D = 4: .274`, `D = 5: .309`, `D = 6: .337`), and removing all adjacent digit pairs still leaves `D = 4: .253 (15/15)` and `D = 5: .267 (14/15)` (`D = 6` not estimable).
- **Descriptive in-range `D = 4` famous-pair wins:** On `30` `D = 4` famous pairs below `2500` (mostly calendar years, sieve-neutral neighbors), `Qwen2.5` wins `0.80` and `Falcon3` wins `0.90` on logits (partial exploratory counter-evidence to a small-divisor sieve inside the horizon).

---

## 4. Detailed Findings (`P1 = 1 interpretive · P2 = 8`)

### `P1-1` (Interpretive Only): The Memorization Mechanism Is Not Uniquely Identified
- Lookup-symmetry evidence rests on a single model (`Falcon3`) in a single quartile (`D = 4 Q2`).
- `Q1 [1001..2500)` contains zero `C_hard` (`spf >= 31`) items by design; `Qwen2.5`'s main signal sits almost entirely in `Q1` (`geo = 0.944`, dropping to `0.580` in `Q2`), so its main panel cannot separate lookup from a range-limited sieve.
- Training-corpus frequency was never directly measured, so "corpus-driven" remains untested.
- The Lean 4 theorems separate idealized oracles (`Small-Divisor Sieve` vs. `Finite-Horizon Lookup`); they do not exclude a range-limited computation.

### `P2` Notes (8 Non-Blocking Technical & Interpretive Qualifications)
1. **Divisor structure does not fully vanish at `D = 4`:** `Falcon3` shows `D = 4 mod 11 delta = +0.0296` (`p_holm18 = 0.0090`), passing Gate 3 only because it sits below the pre-registered `+0.05` effect floor (and it would not survive correction over all `108` divisor tests). `Qwen2.5` also retains `D = 3 mod 7 = +0.1198` (`p_holm6 = 0.0030`).
2. **Low power on `D = 5, 6` famous primes:** With `26` matched pairs, simulated power at the pre-registered threshold is ~`11%`, `53%`, and `97%` for true win rates of `0.65`, `0.75`, and `0.85`.
3. **Fragility of the `3/6` landmark-prefix halo:** Raw logits had no surface/magnitude removal and the `26` neighbors cluster around ~`12` landmarks; after leading-digit matching and landmark clustering, uncorrected one-sided `p` weakens to `0.035` (`OLMo-2`), `0.136` (`Qwen2.5`), and `0.089` (`Llama-3.1`).
4. **Layer-0 null scope:** Layer-0 `Q_surf` annihilation applies only to the four digit-by-digit models. For chunk-tokenized `Llama-3.1`, three-digit numbers are single tokens whose raw Layer-0 embedding already gives `D = 3` AUROC `0.750` after `Q_surf` (`OLMo-2: 0.392`); at `D = 6`, both chunk models retain ~`71–75%` of Layer-0 norm.
5. **Weak yes/no readout instruments on three models:** `bfloat16` quantization leaves `Gemma-2` only `5` distinct logit differences at `D = 5` (`46%` ties) and `Mistral` `15`. At `D = 3`, `OLMo-2`, `Mistral`, and `Gemma-2` barely vary their yes/no logit between primes and composites.
6. **Minor rank-drop fold convention sensitivity:** When a training fold drops rank, an alternative equivalent orthonormal basis shifts cross-validated AUROC by up to `0.0035`; no check or verdict changes.
7. **`D = 3` anchor unsealed (declared):** `39/207` `D = 3` items lie in `DEV_POOL`, and `201..999` were used in prior experiments (`R-J2`, `R-J3`), as explicitly declared in `PROTOCOL.md`.
8. **Stale pre-PIN wording:** `README.md` (updated in this `DOCS` commit) previously stated R-J4 "settles" the question and carried a pre-PIN footer; locked `dataset.py` and `run.py` retain minor stale inline comments (`50/50`, `N = 580`) untouched to preserve `PIN`.

---

## 5. Interpretive Guardrails (Carried Verbatim From Independent Audit)

1. **Report the literal outcome.** R-J4 is `29/31` checks, `2/4` gates, `overall_pass = False`, `MIXED_OR_INCONCLUSIVE`. The pre-registered regime `MEMORIZATION_HORIZON_SUPPORTED` was not awarded and must not be claimed.
2. **Claim a range limit, not a proven mechanism.** Falcon3 and Qwen2.5 show a steep within-four-digit decline in both modalities. This is consistent with finite-range recall, but range-limited computation is not excluded and corpus frequency was not measured.
3. **Lookup symmetry is a one-model result.** Only Falcon3 qualified for the matched `D=4 Q2` test. Its `C_hard vs C_small` values (`.568` geometry, `.578` logit) are not significant but are not proven equal to chance (upper bounds `.661` and `.672`). `Q1` has no `C_hard`, so Qwen's main signal has no equivalent test.
4. **"6/6 collapse at `D=5,6`" is not six horizons.** Only Falcon3 and Qwen2.5 had a strong two-modality `D=3` signal to lose, and Llama had a geometry-only one. For OLMo-2, Mistral and Gemma-2 the long-number null is uninformative about a horizon.
5. **No scale-general small-divisor sieve was detected; do not say divisor structure vanished.** Falcon3 retains a small `D=4 mod 11` signal (`+0.030`, Holm-18 `p = 0.009`) below the pre-registered effect floor, and Qwen2.5 shows `D=3 mod 7` clustering.
6. **Famous-prime memory was not detected, not disproved.** The `0/6` result rests on 26 pairs with low power for moderate effects. In-range `D=4` famous-pair wins are descriptive only.
7. **The `3/6` landmark-prefix halo is descriptive.** It appears on raw logits in OLMo-2, Qwen2.5 and Llama-3.1, is reversed in Mistral and absent in Falcon3. It weakens under leading-digit and landmark-cluster controls, so it may partly reflect magnitude or leading digits.
8. **`15/15` cross-model alignment is not prime geometry.** It shows shared residual structure beyond `Q_surf + lead2`. Exploratory removal of prime and divisor labels leaves it essentially unchanged, so primality is not needed to explain it. It is not evidence of arithmetic computation, and richer digit-pattern or token-chunk structure remains possible.
9. **Llama's `D=3` geometry is partly token-level.** Its three-digit numbers are single tokens and its Layer-0 embedding already gives AUROC `0.750`. The Layer-0 annihilation check applies only to the four digit-by-digit models.
10. **Yes/no logit nulls are weak for Gemma-2, Mistral and OLMo-2.** These models barely vary their answer between primes and composites, and Gemma-2's logit differences are heavily quantized.
11. **Scope is frozen 7B–9B base models, two prompts, one forward pass.** Nothing here speaks to instruction-tuned, chain-of-thought, scratchpad, tool-using or larger models, which may test divisibility step by step.
12. **Formal scope.** The 10 Lean declarations certify idealized arithmetic, projection, oracle and Holm facts only. They prove nothing about the checkpoints, PNT, `ζ(s)` or the Riemann Hypothesis.
