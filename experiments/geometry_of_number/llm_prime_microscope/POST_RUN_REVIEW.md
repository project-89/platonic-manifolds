# Experiment R-J2 Independent Post-Run Audit & Replay Record

**Cold-Start Independent Cross-Model Auditor:** Claude Opus 5.5 (`claudeAgent / claude-opus-5-5`, `effort: high`, strictly read-only, zero file edits, `-B` / `-B -O`).  
**Audit Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 8 P2`)  
**Full Bit-Exact Replay (`-B -O`):** **`REPLAY 100% BIT-EXACT in 834.82s | 6/6 artifacts verified`** (`raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, `receipts.sha256`).

---

## Plain-English Summary of the Audit

The archived results come directly from the exact code locked before opening the sealed `201..999` panel, with zero edits between `PIN` and `ARCHIVE`. Every one of the `73` pass/fail checks was rebuilt from scratch without using the project's scoring code and matched `65/73` (`2/4` full gates: Gate 1 `26/26` PASS, Gate 2 `19/20`, Gate 3 `11/11` PASS, Gate 4 `9/16`). Every headline number was also re-measured straight from the verified activation files on disk and matched to the last digit. Full `-B -O` deterministic replay reproduced all `6/6` deterministic artifacts byte-for-byte.

The audit also sharpened two important mechanistic points:
1. **Why the living alignment helped on raw activations but did nothing after linear spelling removal:** Roughly `40%` of genuine pairs fall below the `4/r` survival threshold in *both* regimes. The real separator is that after linear spelling removal, `21–25%` of *fake* rival pairs still clear `4/r` (vs. only `9–13%` in raw space), shrinking the true–rival separation so the adaptive springs cannot cleanly discard rivals — and on `OLMo–Qwen` `DEC-ORTH`, corruption barely damaged static Procrustes (`0.0071` headroom vs. the `0.02` pre-registered floor).
2. **Why prime separation in Gate 3 is model-specific and calls for a nonlinear/salience follow-up:** Exploratory post-hoc checks showed `Qwen2.5-7B` separates primes even from composites whose smallest prime factor is `>= 17` (`AUROC = 1.000`, `22` items) while its `mult-17/19/23` subharmonic clustering is weak (`<= 0.026`). Meanwhile, `Llama-3.1-8B`'s prime separation is already present in its Layer-0 word embedding table (`0.894`) and vanishes on `"Number: {n}"` (`0.531`), `OLMo-2-7B` is weak (`0.610`), and `Mistral-7B-v0.3` sits below chance (`0.389`).

---

## Technical Custody Receipts

| Check | Result |
|---|---|
| `PIN` commit | `ce2f43161b343ec4bf37546ed27b892ed2ce0ab1` |
| `ARCHIVE` commit (`ARCHIVE^ == PIN`) | `bc501769a15f29eb6f1505923cb8e1feacdd2c90` |
| `PIN..ARCHIVE` diff | Strictly the `7` new files under `results/geometry_of_number/llm_prime_microscope/` (`0` bundle edits) |
| Locked `15`-file `pre_run_bundle_sha256` | `bba92ca921fa5d0c39d380fe5097821400223f7db474fa91bd592cb8a9997171` (`15/15` verified) |
| `receipts.sha256` (`5/5` files) | `raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json` — `5/5 OK` |
| Activation `.npz` archives (`4/4`) | Exact SHA-256 & pinned HF revision matches; `799/799` tokenizer-class verified × `2` prompts; all finite |
| Lean 4 companion (`PlatonicPrimeMicroscope.lean`) | `70e81efa3963af933eb446555241b5ce4a9f3ec652d6ebfa7573b2f944f3d07b` · `12` decls, `0 sorry`, standard axioms only (`-B` & `-B -O`) |
| Offline unit tests (`-B -O`) | `10/10 PASS` |
| Clean-room recomputation (zero `score.py` import) | `73/73` Boolean checks, `0` key/value diffs across sign tests, Holm, item CIs, mirror-clustered CIs, summaries |
| Direct `.npz` activation spot-checks | `Qwen L14/L0`, `Llama L0/L8/L16`, `OLMo↔Llama`, `Mistral prompt`, `Llama↔Mistral RAW/DEC` — exact match |
| Full `-B -O` replay (`run.py --mode replay`) | **`REPLAY 100% BIT-EXACT in 834.82s \| 6/6 artifacts verified`** |
| Path-leak scan & prior locked bundles | `0` workstation path matches; `0`-byte diff on prior locked bundles (`R-X16`, `R-X17`, `R-J1`) |

---

## Disclosed P2 Findings (`8` Non-Blocking Framing & Scope Notes)

1. **Gate 4 DEC-ORTH mechanism (from `raw_arrays.npz`, exploratory post-hoc):** The fraction of true links clearing `4/r` is comparable across RAW (`75.4%` / `61.3%`) and DEC-ORTH (`67.1%` / `58.3%`), whereas rival links clearing `4/r` jump from `8.7%` / `13.1%` (RAW) to `25.0%` / `21.2%` (DEC-ORTH), shrinking the true–rival gap (`0.563/0.407` → `0.316/0.252`). On `olmo_qwen_dec`, corruption headroom (`0.0071`) sits below the pre-registered `+0.02` floor.
2. **Gate 4 `live_beats_discrete_auc` (`4/4`):** Reflects continuous spring score resolution vs. two-valued discrete weights `{0.05, 1.8}` (heavy ties); continuous `align_lie_auc` between `live` and `discrete` is nearly tied (`0.9509 vs 0.9501` RAW `olmo_qwen`, `0.9015 vs 0.8942` RAW `llama_mistral`, `0.7943 vs 0.7945` and `0.7306 vs 0.7340` DEC).
3. **Gate 4 `top-1` checks (`0/4`):** Uninformative due to sparsity on a `399`-item gallery (`5–23` discordant items across `1–11%` hit rates), not evidence that living dynamics degraded top-1 retrieval (`live` beat `procrustes` on `5/5` draws in `olmo_qwen_raw` and `3/5` in `llama_mistral_raw`).
4. **Locked Lean docstring scope:** `sign_test_holm_rank1_bounds_rj2` describes `n = 20` independent splits and provides no calibration or power guarantee for R-J2's `399`-item conditional sign tests or permutation tests.
5. **Pre-run README updated in docs commit:** `llm_prime_microscope/README.md` (outside `BUNDLE_FILES`) updated to reflect final audited results.
6. **Structural `work_auto == 0.0`:** Autonomous-mode certification verified by zero clamp/switch interventions executed (`external_interventions == 0`), not an independent physical work meter.
7. **Borderline passes transparently noted:** `olmo_qwen_raw` cosine gain (`0.0221 vs 0.02`), `Llama-3.1` `mult-7` (`0.0229 vs 0.02`), `Qwen2.5` prompt invariance (`0.531 vs 0.50`), `Llama↔Mistral` RAW cosine (`0.490 vs 0.45`).
8. **Layer-0 emergence baseline:** Digit-by-digit Layer-0 states encode only the final digit, so `Qwen2.5` L0 evaluates to `0.500` by the pre-registered zero-signal rule and cross-tokenizer L0 cosine starts at `0.11–0.13`.

---

## Ten Binding Epistemic Guardrails

1. **Honest Mixed Outcome (`overall_pass = False`):** `2/4` gates (`65/73` checks). No post-hoc rescue, threshold adjustment, or re-run on spent confirmatory integers `201..999`.
2. **Gate 2 Tokenizer-Class Qualification:** Cross-model alignment beats the `9999`-shuffle null on all `6/6` pairs (`p = 0.0001`), but is strongest within matching tokenizer classes (`RAW 0.814 / 0.747` vs. cross-class `0.490–0.572`; `DEC 0.644` for `OLMo↔Llama` vs. `0.301–0.381` otherwise). Do not claim tokenizer-independent universality without this qualification.
3. **Mistral Prompt-Invariance Miss:** Magnitude miss (`0.346 < 0.50`), still clearly above its `9999`-shuffle null maximum (`0.170`, `p_perm = 0.0001`).
4. **Gate 3 Model-Specificity:** Prime-vs-composite separation is **not** universal across all four models: `Qwen2.5-7B` is near-perfect (`0.9992`, prompt-transferring `0.894`), `Llama-3.1-8B` is lexical/L0-present (`0.894` L0 → `0.872` L16) and disappears on `"Number:"` (`0.531`), `OLMo-2-7B` is weak (`0.610`), and `Mistral-7B-v0.3` is below chance (`0.389`).
5. **Linear-Control Boundary:** Linear `Q_dec` (rank `37`) and `Q_ext` (rank `41`) do **not** rule out nonlinear digit interactions (`mod 4` / `mod 8` depend on digit interactions, `mod 11` on alternating digit sums), corpus frequency, cultural salience, or memorized prime lists. Universal `mult-4`/`mult-8` clustering is likely a nonlinear spelling-interaction effect unless excluded by a nonlinear control.
6. **Transductive & DEV-Calibrated Scope:** `Qwen2.5` and `OLMo-2` are DEV-calibrated families; Gate 3 is transductive on `201..999`, testing label exchangeability conditional on the measured geometry.
7. **Gate 4 Robustness Role:** Zero-clamp living `CliffordCLR` ties static Procrustes on clean data (`0.500 vs 0.502`), recovers `48–87%` of corruption loss in RAW (`5/5` draws on both pairs) when rivals rarely clear `4/r`, and yields no gain in DEC-ORTH where `21–25%` of fake rivals clear `4/r`.
8. **Conditional vs. Design-Aware Inference:** Gate 2 primary alignment uses design-aware `9999`-shuffle Procrustes permutations (`p_shuf_perm = 0.0001`); item-level sign tests and bootstrap CIs in Gates 2 and 4 are conditional on the fixed `400/399` split, fitted maps, and primary corruption draw.
9. **Lean 4 Proof Boundary:** The `12` verified Lean 4 declarations certify exact algebraic identities, linear confound annihilation, and conditional continuous-time flow laws — they prove nothing about neural-network checkpoint behavior, the Prime Number Theorem, $\zeta(s)$, or the Riemann Hypothesis.
10. **Strict Confirmatory vs. Exploratory Separation:** Post-hoc probes (including `Qwen2.5` smallest-prime-factor `>= 17` `AUROC = 1.000` with weak `mult-17/19/23 <= 0.026`, and the `raw_arrays.npz` `> 4/r` rival-fraction diagnostics) are explicitly labeled **`PRELIMINARY / EXPLORATORY`**, never confirmatory.
