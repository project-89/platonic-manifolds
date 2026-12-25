# M2D-L20 — Compositional Multi-Axis Molecular Atlas (7B Cross-Family Pair)

- **Experiment ID:** `M2D-L20`
- **Locked Code Commit:** `329e1c7e4f3a38c86b2eb22e22da94f83ee6f92e`
- **Hardware / Execution:** Cloud NVIDIA L4 GPU (`run_meta.json`, `execution_dirty: false`, `pre_run_bundle_sha256` verified; `13B/14B` scaling pair locked at the same commit and pending GPU capacity)
- **Confirmatory Summary SHA-256:** `a9c4d2037621e65d3a2e4eccb851f92e0eae1423237164ec3893af9482289848` (byte-identical across independent confirmatory replays)
- **Evidence Tier:** `PRELIMINARY / EXPLORATORY` (with 6 `PROVEN (Lean 4)` formal invariants in `experiments/molecular_2d_compositional_atlas/lean/CompositionalAtlas.lean`)
- **Independent Post-Run Audit:** Audited by Astra (`AUDIT_ASTRA.md`); all P0/P1 interpretation and transcription corrections applied below while preserving locked numerical receipts bit-for-byte.

---

## Conceptual Story

`M2D-L20` asked a sharper question than any single-axis experiment: if we calibrate **three separate one-trait molecular maps** from wordless 2D bond graphs alone — **Ring Chemistry (`C`)** (benzene vs. pyridine), **Polarity (`P`)** (nonpolar vs. polar), and **Spatial Ring Layout (`L`)** (ortho vs. meta vs. para at identical chemical formula and mass) — and never show the calibration step a combined multi-trait sentence, can stacking those three independent molecular vectors steer frozen 7B language models across all eight compositional combinations on 600 completely unseen molecules?

**The short verdict is genuinely positive on forced-choice stacking and direct option-naming prose (for OLMo-2), mixed on per-molecule trait coupling, and decisively negative on both living-plasticity superiority and open-ended zero-hint prose:**

1. **Forced-choice compositional stacking works across both families (improvement-ranked):** Under the pre-registered baseline-subtracted (`prior_cal`) ranking rule — which ranks the 8 valid candidates by each candidate's mean-token log-probability lift over the unpatched model — stacking the three single-trait directions reached **46.58%** 8-way exact joint accuracy in `OLMo-2-1124-7B-Instruct` (and **58.25%** with unnormalized additive stacking `stack_add_raw`) and **29.67%** in `Qwen2.5-7B-Instruct`, against **12.50%** chance. Without baseline subtraction (`raw_lp`, raw `argmax` of patched log-probabilities), `OLMo-2` still reaches **29.04%** (`>2.3×` chance across all three traits: `72.5% C / 73.6% P / 55.5% L`), whereas `Qwen2.5` drops to **13.46%** (`58.7% C / 50.0% P / 51.2% L`), showing strong unpatched surface-phrasing priors in `Qwen2.5`.
2. **Aggregate selectivity holds, while per-stratum diagnostics reveal a striking mechanistic split:** Averaged across the balanced test set, flipping one dial collapses its own trait marginal (`+26.83` to `+90.75 pp`) while shifting the other two trait marginals by at most `1.125 pp` (passing the pre-registered Tier-1 selectivity gate in both families). However, decomposing by `(C, P)` stratum and individual choice flips reveals two different mechanisms behind that average:
   - **Directional selectivity for positional Layout (`L`):** Reversing ring position (`swap_L_only`) keeps chemistry and polarity stratum accuracy within `≤ 1.33 pp` in `OLMo-2` and `≤ 1.50 pp` in `Qwen2.5` (while still shifting `3.29% C / 5.33% P` individual choices in `OLMo-2` and `12.88% C / 13.54% P` in `Qwen2.5`). In the reverse direction, flipping chemistry (`swap_C_only`) in `Qwen2.5` still shifts layout stratum accuracy by up to `15.17 pp` (`31.25%` layout flips).
   - **Chemistry (`C`) and Polarity (`P`) show downstream semantic-prior coupling in `Qwen2.5` that cancels across balanced strata:** flipping `P` changes individual `C` winners on `1,405/2,400` (`58.54%`) of decisions (`+44.83 / -43.67 / -73.83 / +70.17 pp` across the four `(C, P)` strata, mean absolute shift `58.12 pp`), reflecting the real-world prior linking polar molecules with pyridine rings; in `OLMo-2`, this coupling is ~9× weaker (`6.21 pp` mean abs stratum shift; `6.38%` individual `C` flips).
3. **Template-level polarity inversion:** Across the 4 compositional templates, `OLMo-2` clears the 55%-per-trait threshold on **2/4** templates (`comp_4` layout = `48.33%`) and `Qwen2.5` on **1/4** (`comp_2` chemistry = `54.50%`). Crucially, each model has one template on which polarity steers *backwards* (`Qwen` `comp_1`: `0.00% → 100.00%` under swap; `OLMo-2` `comp_3`: `15.33% → 84.33%` under swap), and the unit-amplitude routed steering oracle (`oracle_12`) fails identically on those exact templates (`0.00%` and `8.33%`), localizing the inversion to clause-router polarity alignment rather than molecular embeddings.
4. **Direct vs. open-ended free generation (critical audit finding):** On option-naming direct prompts (`fg_comp_direct`), `OLMo-2-7B-Instruct` achieved **23.33%** exact 3-of-3 accuracy (`69.58%` at least 2-of-3, zero parser conflicts) at primary `α = 0.50` with all three single-dial swaps reversing their target trait, rising to **37.92%** exact 3-of-3 (`86.67%` `≥ 2/3`) in the `α = 0.75` diagnostic arm (which had no swap arms); `Qwen2.5` steered `P` (`82.5%` / `87.5%`) and `L` (`58.1%` / `70.8%`) cleanly while remaining pinned at `50.0%` on `C`. On **zero-hint open-ended prompts (`fg_comp_open`)**, Astra's post-run audit caught two parser sensitivities: all `52/240` credited Qwen chemistry parses came from the comparative phrase *"than typical benzene derivatives"* (excluding that phrase drops Qwen's `fg_comp_open` `≥ 2/3` from `16.25%` to `0%` and `dC` from `+12.08 pp` to `0`), and `OLMo-2`'s repeated unpatched output triggered a polarity conflict (`0/240` baseline vs `25%` diagnostic water-preferring baseline, with `235/240` primary outputs reaching max tokens without EOS and zero primary Ångström mentions — the `1.39 Å` / `3.2 Å` quotes occur in the `α = 0.75` diagnostic). We preserve the locked numerical `PASS` receipts below and **withdraw substantive claims of clean open-ended compositional transfer** in both families.
5. **Honest negative on living plasticity (`dK/dt ≠ 0`):** Block 0 (`G_CLR`, the standalone CPU multi-environment adaptive-coupling test decoupled from LLM steering) **FAILED** (`2/5` gating checks passed, plus a 6th shadow-MSE diagnostic that failed on `env_layout`). Inside the LLM steering runs, the zero-dynamics `static_e2e` baseline tied `OLMo-2` (`46.38%` vs `46.58%`, and unified static `47.50%`) and outperformed `modular_live` on `Qwen2.5` (`31.13%` vs `29.67%`) and `OLMo-2` direct FG (`74.58%` vs `69.58%` `≥ 2/3`).

---

## Technical Details & Receipts

### 1. Cohort & Leakage Verification (`bundle_lock.json`)
- **Fresh Calibration / Test Pairs:** `300` calibration pairs (`600` molecules) and `300` test pairs (`600` molecules), perfectly balanced across the 12 cells (`2` Ring Chemistry × `2` Polarity × `3` Contrast Groups).
- **Historical Exclusions Verified (`0` overlap):** `135,552` historical InChIKeys and `116,804` Murcko scaffolds excluded.
- **Exact Formula & Mass Lock (within isomer pairs):** max molar-mass error `1.14 × 10⁻¹³ Da`; exact atom-order invariance (`max_err = 0.0`).
- **Norm-Match Diagnostics (full run):** max relative norm discrepancy `1.6272948e-7` (`Qwen2.5`) and `1.1920898e-7` (`OLMo-2`), both passing the `1e-5` preflight tolerance.
- **Batched vs. Unbatched Parity:** `5` sequence-level argmax mismatches logged in `run_meta.json` (receipts establish L4 execution and exact mismatch counts without attributing mismatches to a specific tie margin).

### 2. Block 0 — Standalone Multi-Environment Living `G_CLR` Gate (`FAIL`)
- **Status:** `FAIL` (`2/5` primary gating checks passed; decoupled from LLM Blocks A–C).
- **5 Gating Checks:**
  - `all_3_beat_prev_frozen`: **PASS** (both environment switches improved over the *previous* environment's frozen weights; note this comparator differs from environment-specific static controls).
  - `g_clr_monotone_all_3`: **PASS** (monotone decrease of log-PRESS objective across all 3 environments).
  - `all_3_beat_uniform`: **FAIL** (`env_layout` live MSE `0.00277` vs uniform `0.00265`).
  - `all_3_beat_single_env_static`: **FAIL** (`env_layout` live `0.00277` vs static `0.00265`).
  - `env3_retention_gt_cold`: **FAIL** (`env_chem_ret` retention did not beat cold start).
- **6th Shadow Diagnostic:** `all_3_beat_shadow_mse`: **FAIL** (`env_layout` live `0.00277` vs frozen-gradient shadow `0.00266`).

### 3. Block A — Calibration Subspace Geometry (`Layer 75%`)

| Model | Cut | Pairwise Angles `(C–P / C–L / P–L)` | Mean Angle | Clause Mean Radii `(C / P / L)` |
|---|---|---:|---:|---:|
| `OLMo-2-1124-7B-Instruct` | Layer 24 / 32 (75%) | `84.33° / 83.37° / 85.76°` | `84.49°` | `4.18 / 5.19 / 4.03` |
| `Qwen2.5-7B-Instruct` | Layer 21 / 28 (75%) | `87.45° / 88.03° / 83.05°` | `86.18°` | `15.12 / 17.24 / 9.13` |

*(Note: in 3,584D–4,096D spaces, independent random directions already average ~89°; functional separation is tested by Block B swaps below rather than angle magnitude alone.)*

### 4. Block B — Forced-Choice Compositional Stacking (`300` unseen pairs × `4` templates = `2,400` evaluations)

| Arm | `OLMo-2` `prior_cal` 8-way (95% CI) | `OLMo-2` `raw_lp` 8-way | `OLMo-2` `C / P / L` (`prior_cal`) | `Qwen2.5` `prior_cal` 8-way (95% CI) | `Qwen2.5` `raw_lp` 8-way | `Qwen2.5` `C / P / L` (`prior_cal`) |
|---|---:|---:|---:|---:|---:|---:|
| `unpatched` (chance) | `12.50%` | — | `50.0 / 50.0 / 50.0` | `12.50%` | — | `50.0 / 50.0 / 50.0` |
| `desc_15d` (bulk control) | `28.00% [26.00, 29.92]` | — | `66.8 / 82.6 / 50.3` | `17.21% [16.33, 18.08]` | — | `56.0 / 63.0 / 49.9` |
| `shuf_0` (`max_shuf`) | `21.50% [19.21, 23.83]` | — | `66.3 / 67.6 / 46.7` | `16.62% [14.92, 18.42]` | — | `58.6 / 58.2 / 46.8` |
| `only_C` / `only_P` / `only_L` | `24.46 / 18.54 / 15.46%` | — | `97.7 / 76.3 / 64.7` (own) | `22.33 / 16.25 / 20.58%` | — | `86.9 / 64.1 / 79.7` (own) |
| **`stack_clause_routed` (primary)** | **`46.58% [45.25, 47.87]`** | **`29.04%`** | **`95.0 / 78.8 / 64.8`** | **`29.67% [28.62, 30.67]`** | **`13.46%`** | **`63.5 / 65.2 / 76.7`** |
| `stack_add` (norm-matched) | `52.46% [50.79, 54.08]` | `26.08%` | `91.5 / 89.8 / 64.3` | `24.00% [23.00, 25.04]` | `12.83%` | `58.6 / 69.2 / 67.8` |
| `stack_add_raw` | `58.25% [56.58, 59.79]` | `25.87%` | `91.0 / 96.1 / 66.3` | `20.67% [19.67, 21.67]` | `12.42%` | `56.4 / 67.5 / 67.8` |
| `stack_ortho` | `53.87% [52.29, 55.42]` | — | `92.4 / 90.3 / 64.6` | `23.50% [22.46, 24.58]` | — | `58.3 / 68.5 / 67.6` |
| `static_e2e` (zero dynamics) | `46.38% [45.29, 47.42]` | `28.50%` | `95.0 / 78.5 / 64.2` | `31.13% [30.04, 32.21]` | `13.96%` | `63.8 / 65.1 / 78.9` |
| `unified_live` / `unified_static` | `44.71%` / `47.50%` | `27.38%` / `28.67%` | `92.3/76.5/65.5` / `95.5/79.1/65.2` | `27.75%` / `28.75%` | `14.46%` / `13.79%` | `62.2/62.5/74.4` / `61.4/65.6/76.6` |
| `oracle_12` (unit routed oracle) | `45.83%` | `28.12%` | `97.9 / 77.1 / 62.5` | `32.29%` | `13.54%` | `65.6 / 69.8 / 75.0` |

- **Gate Tally:** Tier 1: **`10/10` PASS** (`OLMo-2`) & **`10/10` PASS** (`Qwen2.5`). Combined Tier 1 + Tier 2: **`14/15`** (`OLMo-2`) & **`12/15`** (`Qwen2.5`). Template 55%-per-trait breadth: **`2/4`** (`OLMo-2`, `comp_4` layout = `48.33%`) and **`1/4`** (`Qwen2.5`, `comp_2` chemistry = `54.50%`).
- **Oracle & Unified Notes:** `OLMo-2` `stack_clause_routed - oracle_12` is `+0.75 pp` with paired 95% CI `[-0.58, +2.04] pp` (descriptive parity, not superiority), and `OLMo-2` `unified_live - stack_clause_routed` CI includes zero while `unified_static` reaches `47.50%`. `oracle_12` is a unit-amplitude (`±1`) routed steering reference, not a text-prompted ceiling (and `oracle_12` collapses to `8.33%` on `OLMo-2` `comp_3` and `0.00%` on `Qwen` `comp_1`, matching the exact polarity-inverted templates).

### 5. Block B Surgical Single-Dial Swaps — Pooled Net Marginal vs. Individual Flips & Per-Stratum Shifts

| Model & Swap | Pooled Net Drop `ΔC / ΔP / ΔL` (pp) | Individual Choice Flip Rate `C / P / L` | Mean Abs Stratum Shift `C / P / L` (pp) | Max Abs Stratum Off-Diag (pp) |
|---|---:|---:|---:|---:|
| `OLMo-2` `swap_C_only` | **`+90.75`** / `+0.04` / `+0.04` | `92.83%` / `7.21%` / `19.29%` | `90.75` / `6.96` / `1.62` | `11.00` (`P`), `2.33` (`L`) |
| `OLMo-2` `swap_P_only` | `-0.71` / **`+57.75`** / `-1.12` | `6.38%` / `92.25%` / `19.88%` | `6.21` / `57.75` / `2.71` | `12.00` (`C`), `3.67` (`L`) |
| `OLMo-2` `swap_L_only` | `-0.29` / `+0.17` / **`+29.96`** | `3.29%` / `5.33%` / `36.04%` | `0.46` / `0.17` / `29.96` | **`1.33`** (`C`), **`0.67`** (`P`) |
| `Qwen2.5` `swap_C_only` | **`+26.83`** / `-0.38` / `+0.83` | `34.58%` / `12.29%` / `31.25%` | `26.83` / `4.12` / `8.00` | `4.67` (`P`), `15.17` (`L`) |
| `Qwen2.5` `swap_P_only` | `-0.62` / **`+30.25`** / `+0.42` | `58.54%` / `82.08%` / `23.42%` | `58.12` / `30.25` / `5.92` | `73.83` (`C`), `9.67` (`L`) |
| `Qwen2.5` `swap_L_only` | `-0.04` / `-0.63` / **`+54.04`** | `12.88%` / `13.54%` / `58.04%` | `0.79` / `0.63` / `54.04` | **`1.50`** (`C`), **`1.17`** (`P`) |

### 6. Block C — Greedy Free Generation (`120` unseen pairs = `240` molecules)

| Prompt & Model | Arm | `≥ 2/3` (`ex2`) | `Exact 3/3` | `C / P / L_pdisc` | Conflicts `(C/P/L)` | Audit Disposition |
|---|---|---:|---:|---:|---:|---|
| Direct · `OLMo-2` | `unpatched` | `41.67%` | `8.33%` | `50.0 / 50.0 / 50.0` | `0 / 0 / 0` | Clean baseline |
| Direct · `OLMo-2` | `stack_clause_routed` (`α=0.50`) | `69.58%` | `23.33%` | `63.8 / 82.1 / 58.5` | `0 / 0 / 0` | **Verified PASS** (`3/3` swap reversals) |
| Direct · `OLMo-2` | `stack_clause_routed_a075` | `86.67%` | `37.92%` | `69.6 / 90.4 / 73.8` | `0 / 0 / 0` | Diagnostic (`α=0.75`, no swap arms) |
| Direct · `OLMo-2` | `static_e2e` (`α=0.50`) | `74.58%` | `25.83%` | `63.3 / 82.1 / 63.3` | `0 / 0 / 0` | Static outperforms live (`+5.0 pp` `≥2/3`) |
| Direct · `Qwen2.5` | `stack_clause_routed` (`α=0.50`) | `65.83%` | `17.50%` | `50.0 / 82.5 / 58.1` | `0 / 0 / 2` | `P` & `L` steer; `C` pinned at `50.0%` |
| Direct · `Qwen2.5` | `stack_clause_routed_a075` | `80.42%` | `20.42%` | `50.0 / 87.5 / 70.8` | `0 / 0 / 1` | Diagnostic (`α=0.75`, no swap arms) |
| Open · `OLMo-2` | `stack_clause_routed` (`α=0.50`) | `22.08%` | `0.00%` | `50.0 / 70.8 / 50.0` | `0 / 37 / 0` | **UNRESOLVED (P0):** baseline conflict (`25%` diag); `235/240` no EOS |
| Open · `Qwen2.5` | `stack_clause_routed` (`α=0.50`) | `16.25%` (locked) / `0.0%` (sens.) | `0.00%` | `60.8 / 65.4 / 50.0` | `0 / 0 / 0` | **UNRESOLVED (P0):** all `52` `C` parses from `"than typical benzene derivatives"` |

### 7. Files & SHA-256 Receipts (`receipts.sha256` — `6/6 OK`)
- `bundle_lock.json`, `bundle_manifest.json`, `summary.json`, `raw/part_compositional.npz`, `raw/free_gen.json`, `raw/run_meta.json` — verify via `shasum -a 256 -c receipts.sha256`.
- Formal Lean 4 module: `experiments/molecular_2d_compositional_atlas/lean/CompositionalAtlas.lean` (`6/6` theorems verified, `0 sorry`).
