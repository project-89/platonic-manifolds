# M3D-26 (`tare3d01`) · Molecule-Blind Prompt Taring & Continuous Living CLR Switching Results

## Story Emerging from the Data

### 1. What we were testing
In our previous study, two frozen seven-billion-parameter language models failed the joint ring-stereochemistry gate on locked open-ended prompt wordings: one model collapsed almost completely, and the other still degraded sharply on puckered six-membered rings and showed a large inversion between two routing styles. We wanted to test two core physical ideas without training any neural weights or touching any stereochemistry labels:

1. **Molecule-blind prompt taring:** Every prompt wording naturally biases a frozen language model toward one verbal answer before any molecule is ever shown. Could we measure that wording-specific tipping point purely on synthetic text calibration probes—completely blind to every molecule—shift the physical input center to that tipping point, and prospectively rescue the locked open-ended ring prompts across both models? And would that single offset explain why the two routing methods inverted on one model and why puckered six-membered rings degraded?
2. **Continuous living lattice adaptation across changing environments:** When a living coupled-oscillator lattice calibrates continuously across a changing sequence of molecular families—starting on acyclic alkenes, switching to chiral stereocenters, and switching back to a fresh disjoint set of alkenes, without ever resetting its internal state—does it genuinely reorganize its channel balance on the fly, and does that reorganization improve both continuous geometric precision on held-out molecules and downstream verbal reporting over frozen and static baselines?

### 2. What passed, what failed, and what stayed unavailable
The results came back **cleanly mixed, with one decisive win, one honest failure, and three clean boundary findings**:

- **Prospective rescue of the previously failed joint ring gate passed decisively.** On both independent seven-billion-parameter models, molecule-blind taring lifted the locked open-ended ring prompts to near-perfect paired accuracy on brand-new molecules, while exact sign reversal flipped almost every answer and every geometric negative control collapsed.
- **Taring also rescued the locked chiral prompt and two new chiral prompt wordings.** On the locked chiral prompt, three-dimensional reflection flipped every single pair while blind geometric controls stayed completely identical, and completely independent conformer embeddings agreed on every single pair and molecule verdict. The two qualifying new chiral prompts likewise reached high accuracy with near-total mirror inversion and complete blind-control invariance.
- **Broad prompt generalization and perspective reversal stayed unavailable at pre-run screening**, and descriptive follow-up confirmed why: some prompt wordings lock a frozen model onto bare chemistry words or a single answer regardless of steering, and neither seven-billion-parameter model reverses clockwise versus counterclockwise polarity when asked to look from the opposite viewing direction—even when handed literal text labels without any physical injection at all.
- **Continuous living adaptation passed its mechanistic certification cleanly, yet failed its strict compound functional gate.** The living lattice visibly and reversibly shifted its channel balance as the calibration environment changed from acyclic alkenes to chirality and back to disjoint alkenes. On continuous error over held-out molecules, it decisively beat every mandatory baseline when switching back to the alkene-to-ring regime, yet lagged two controls during the noisier chiral phase—and downstream verbal reporting saturated at the same high ceiling across almost every non-shuffled method.

### 3. Mechanically, why the system behaved this way
Every puzzle from the previous study resolved into one coherent physical picture:

- **Frozen language models behave like biased threshold comparators.** Each prompt wording sits some distance away from the model's internal decision boundary. Puckered six-membered rings naturally produce smaller continuous three-dimensional geometric signals than flatter five-membered rings, so whenever a prompt's boundary sits off-center, puckered rings fall short of the threshold while flatter rings still cross it. Likewise, one model's large untared inversion between dynamic and constant routing disappeared completely once each routing mode was centered at its own tipping point—strongly supporting a calibration-offset explanation rather than an inherent flaw in dynamic routing.
- **Once centered, binary speech reads the sign and saturates magnitude.** Centered continuous signals, magnitude-shuffled signals, and pure sign signals all reached the exact same verbal ceiling on ring stereochemistry and nearly the same ceiling on chirality. The tared boundary is a broad, sturdy plateau rather than a fragile razor's edge, which is great news for reliable steering—but it also means a binary verbal decoder cannot distinguish fine continuous precision gains once all reasonable methods agree on the sign.
- **Prompt taring must match each prompt's polarity and operating range.** Two qualifying new chiral prompts had opposite-sign tipping points from the original chiral prompt; reusing the old prompt's opposite-sign tare on them destroyed verbal accuracy completely, whereas applying positive tares in their broad operating range lifted both to near-ceiling accuracy.
- **Continuous living adaptation revealed an honest inertia bottleneck.** When switching from clean alkenes into noisier chiral molecules, the living lattice raised its effective regularization while shedding weight from the now-absent normal-bundle channel more slowly than the finite phase horizon allowed. As a result, a static weight allocation or the previously tuned sharper regularizer briefly edged it out during the chiral phase, even though continuous handoff consistently beat restarting from scratch and cleanly beat all four mandatory baselines upon returning to the disjoint alkene-to-ring phase.

### 4. What this tells us to try next
- **Test graded, multi-level or continuous verbal readouts** (such as puckering magnitude, dihedral angle buckets, or confidence-graded geometric descriptions) rather than binary two-class speech, because binary decoders saturate as soon as sign accuracy reaches ceiling and hide continuous precision advantages of living dynamics.
- **Address inactive-channel inertia in continuous living dynamics** by testing faster relaxation or explicit zero-variance channel decay when a physical modality vanishes across an environment switch, while preserving exact budget conservation and strict positivity.
- **Treat perspective-conditioned chirality reversal as a base-model reasoning boundary**, not a steering-depth bug: future tests of viewpoint reversal should either verify that the recipient model passes the literal-text viewpoint-reversal positive control first or test stronger spatial-reasoning recipients.

---

## Technical Details & Receipts

- **Evidence Tier:** `PRELIMINARY / EXPLORATORY` (reproducible pre-registered confirmatory & mechanistic evaluation; formal Lean 4 theorems certify mathematical closure properties only, not downstream LLM compliance).
- **Locked Pre-Run Commits (`platonic-manifolds/main`):**
  - Commit 1a (Stage-1 co-design, 13 Lean 4 theorems, screen engine): `920a9f19a01d9df8fb593eca73c0b3ba47113f75`
  - Commit 1b (Protocol, 124 PubChem shard pins, screen receipt, exclusion corpus): `08e3945a0d23db8379a4fd48cdd0014f5d2ca78a`
  - Commit 2a (Fresh 600-pair cohorts, orientation-blind doses, GPU & analyzer): `ab331707a9d146fd21b2b56df972dd378fceb4e4`
  - Commit 2 (R1 audit fixes, `TARE3D_AMENDMENT_V1.md`, stereo-addressed ring puckering fix): `b1f5033db2e6270ef85c419875ffb9deb8b76754`
  - Commit 2b (Astra R2 read-only approval `APPROVE FOR GPU RUN`): `90b95c06fd1bc826961a10ac630b7ce03ea078d7`
- **GPU Execution (`raw/gpu_meta.json`):** NVIDIA L4 (PyTorch `2.14.1+cu130`, Transformers `5.24.1`, NumPy `2.4.6`), total wall time `5,495.1s` (`Qwen2.5-7B-Instruct`: `3,005.5s`, `0/60` non-tie preflight mismatches, `10/60` raw tie-qualified mismatches; `OLMo-2-1124-7B-Instruct`: `2,489.5s`, `0/60` raw & non-tie preflight mismatches; `zero_u_err = 0.0`, `fc_tail_vs_full_max_diff = 0.0`, `pre_assist_err = 0.0`, `header_w_max = 0.0` on both models).
- **Deterministic Replay Verification:** `tare3d_analyze.py --verify` returned **`[VERIFY PASS]`** (bit-exact reproduction of `summary.json`, `comparison.html`, and all `14` entries in `receipts.sha256`).

---

### 1. Fixed Holm-5 Confirmatory Family (`m = 5`, `α = 0.05`)

| Test | Description | Pre-Run Eligibility | Raw `p` | Holm-5 `p` | Verdict |
|---|---|---|---:|---:|---|
| **`T1`** | Prospective rescue of M3D-25's failed joint `G1` ring-open gate (`Qwen ring_open_1` ∧ `OLMo-2 ring_open_3`) | **ELIGIBLE** (2/2 recipients) | `0.0001` | **`0.0005`** | **`PASS`** |
| **`T2`** | Generalization across 4 new ring prompts (`≥ 3/4` per model) | `UNAVAILABLE` (`0/4` Qwen, `0/4` OLMo-2) | `1.0000` | `1.0000` | **`UNAVAILABLE`** |
| **`T3`** | Generalization across 4 new chiral prompts (`≥ 3/4` on Qwen) | `UNAVAILABLE` (`2/4` qualified: `t3_0`, `t3_3`) | `1.0000` | `1.0000` | **`UNAVAILABLE`** |
| **`T4`** | Multi-depth viewpoint-reversal FC (`away` vs `toward`) | `UNAVAILABLE` (`0/6` at all depths & `0/6` literal text `R/S`) | `1.0000` | `1.0000` | **`UNAVAILABLE`** |
| **`T5`** | Continuous Living CLR switching (`A₁ → C → A₂`, `T5a ∧ T5b`) | **ELIGIBLE** (`T5a` 9/9 PASS; `T5b` CPU ∧ Speech) | `1.0000` | `1.0000` | **`FAIL`** |

---

### 2. `T1` Prospective Rescue of M3D-25's Failed Joint `G1` Ring Gate (`PASS`, `Holm p = 0.0005`)

In M3D-25, the joint `G1` gate failed (Qwen collapsed while OLMo-2 individually cleared its gate at `p = 0.000142328` yet still suffered `r6` degradation and a `-31.11 pp` untared `const > dyn` inversion). Here, both recipients passed **every** pre-registered confirmatory gate (`hygiene_ok = True`, `p_recipient = 0.0001` bounded by `9,999` stratified permutations):
- Exact `100.0%` (`1,440 / 1,440` rows per recipient) GPU-vs-CPU reassignment correspondence on **both generated text AND generated token-ID sequences** (`4/4` replicates × `360` molecules).
- `parsed_cov = 100.0%`, `conflict_max = 0.0%`, `trunc_frac = 0.0%`, `clip_frac = 0.0%` on `tared_live` for both models.

#### 2a. Full `B_test` (`180` Pairs, `360` Molecules) Arm Comparison

| Arm | Qwen `ring_open_1` (`t = -0.734375`, `α = 0.75`) Both-Correct / Exact Acc | OLMo-2 `ring_open_3` (`t = -0.890625`, `α = 1.00`) Both-Correct / Exact Acc |
|---|---:|---:|
| **`tared_live`** | **`99.44%`** / `99.72%` (`179/180`) | **`99.44%`** / `99.72%` (`179/180`) |
| `hist_untared` | `22.22%` / `61.11%` | `69.44%` / `84.72%` |
| `amp_matched_untared` | `22.22%` / `61.11%` | `69.44%` / `84.72%` |
| **Prospective rescue (`tared_live − amp_matched`)** | **`+77.22 pp`** (`p = 1.43e-42`) | **`+30.00 pp`** (`p = 5.55e-17`) |
| `tared_swap` (`both_reversed` / `exact_acc`) | `0.00%` (**`99.44%` rev**) / `0.28%` (`p = 3.18e-52`) | `0.00%` (**`99.44%` rev**) / `0.28%` (`p = 3.18e-52`) |
| `tared_local_plane` | `98.33%` / `99.17%` (`p = 0.25` vs live) | `98.33%` / `99.17%` (`p = 0.25` vs live) |
| `tared_mag_shuf` | `99.44%` / `99.72%` (`p = 1.00` vs live) | `99.44%` / `99.72%` (`p = 1.00` vs live) |
| `tared_sign_only` | `99.44%` / `99.72%` (`p = 1.00` vs live) | `99.44%` / `99.72%` (`p = 1.00` vs live) |
| `untared_sign_only` | `99.44%` / `99.72%` | `99.44%` / `99.72%` |
| `tared_metric_ratio` (control) | `13.89%` / `52.22%` (`p = 4.38e-47`) | `13.33%` / `52.78%` (`p = 2.19e-47`) |
| `tared_blind_2d` (control) | `0.00%` / `50.00%` (`p = 1.31e-54`) | `0.00%` / `50.00%` (`p = 1.31e-54`) |
| `tare_only_dyn` (control) | `0.00%` / `50.00%` (`p = 1.31e-54`) | `0.00%` / `50.00%` (`p = 1.31e-54`) |
| `unpatched` | `0.00%` / `50.00%` | `0.00%` / `50.00%` |
| `tared_reassign_0..3` (4 GPU reps) | `24.44%–27.78%` (`9,999`-perm `p = 0.0001`) | `24.44%–27.78%` (`9,999`-perm `p = 0.0001`) |

#### 2b. Per-Cell Ring Breakdown (`36` Pairs/Cell) & Cremer–Pople Puckering `Q`

| Cell | Mean `Q` (Å) | Mean `|s_nb|` | Qwen Untared → Tared (`Δ`) | OLMo-2 Untared → Tared (`Δ`) |
|---|---:|---:|---:|---:|
| `r5_d1` | `0.3739` | `0.9909` | `52.78% → 100.00%` (`+47.22 pp`) | `100.00% → 100.00%` (`+0.00 pp`) |
| `r5_d2` | `0.3818` | `0.9846` | `38.89% → 100.00%` (`+61.11 pp`) | `97.22% → 100.00%` (`+2.78 pp`) |
| `r6_d1` | `0.6458` | `0.8659` | `11.11% → 97.22%` (`+86.11 pp`) | `66.67% → 97.22%` (`+30.56 pp`) |
| `r6_d2` | `0.6328` | `0.8732` | `2.78% → 100.00%` (`+97.22 pp`) | `61.11% → 100.00%` (`+38.89 pp`) |
| `r6_d3` | `0.6614` | `0.8258` | `5.56% → 100.00%` (`+94.44 pp`) | `22.22% → 100.00%` (`+77.78 pp`) |
| **Pooled `r6` (`108` pairs)** | — | — | **`6.48% → 99.07%` (`+92.59 pp`, `p = 7.89e-31`)** | **`50.00% → 99.07%` (`+49.07 pp`, `p = 1.11e-16`)** |

- **Cremer–Pople puckering correlations (stereo-addressed ring `Q`):**
  - All `180` rings: `Spearman ρ(Q, |s_nb|) = −0.8339` (`p = 8.15e-48`); within `108` `r6` rings alone: `ρ = −0.4476` (`p = 1.20e-6`).
  - `Spearman ρ(Q, rescue)`: Qwen all rings `+0.4498` (`p = 2.37e-10`), `r6`-only `+0.0873` (`p = 0.369`, since Qwen untared was already near floor `2.8%–11.1%` across all `r6` cells); OLMo-2 all rings `+0.6003` (`p = 5.25e-19`), `r6`-only **`+0.4144` (`p = 8.25e-6`)**.
- **`2×2` Amplitude-by-Taring Factorial (`I = [Y(T,C) − Y(0,C)] − [Y(T,S) − Y(0,S)]`):**
  - Qwen: `Y(0,C) = 22.22%`, `Y(0,S) = 99.44%`, `Y(T,C) = 99.44%`, `Y(T,S) = 99.44%` → `I = +77.22 pp`, 95% CI `[+71.11, +83.33] pp`, `p_KL = 1.04e-6`.
  - OLMo-2: `Y(0,C) = 69.44%`, `Y(0,S) = 99.44%`, `Y(T,C) = 99.44%`, `Y(T,S) = 99.44%` → `I = +30.00 pp`, 95% CI `[+23.33, +36.67] pp`, `p_KL = 0.131`.

#### 2c. `2×3` Routing-by-Offset Matrix (Testing the Calibration-Offset Explanation of OLMo-2's `const > dyn` Inversion)

Matched amplitude budget `D_common`: Qwen `1.140625` (`t_dyn = -0.734375`, `t_const = -0.859375`); OLMo-2 `1.109375` (`t_dyn = -0.890625`, `t_const = -0.437500`).

| Cell / Contrast | Qwen `ring_open_1` | OLMo-2 `ring_open_3` |
|---|---:|---:|
| `D0` (dyn, untared `t=0`) | `22.22%` | `69.44%` |
| `C0` (const, untared `t=0`) | `0.00%` | `95.56%` |
| **`D0 − C0` (untared routing gap)** | **`+22.22 pp`** (`p = 9.09e-13`) | **`−26.11 pp`** (`p = 7.11e-15`, reproduces M3D-25 inversion) |
| `DD` (dyn, own `t_dyn`) | `99.44%` | `99.44%` |
| `CC` (const, own `t_const`) | `99.44%` | `99.44%` |
| **`DD − CC` (properly tared routing gap)** | **`0.00 pp`** (`95% CI [0, 0]`, `p = 1.0`) | **`0.00 pp`** (`95% CI [0, 0]`, `p = 1.0`) |
| `DC` (dyn, wrong `t_const`) | `99.44%` (`DC − CC = 0.00 pp`) | `95.56%` (`DC − CC = −3.89 pp`, `p = 0.0078`) |
| `CD` (const, wrong `t_dyn`) | `99.44%` (`DD − CD = 0.00 pp`) | `98.89%` (`DD − CD = +0.56 pp`, `p = 0.50`) |
| **Calibration shift `(DD−CC) − (D0−C0)`** | **`−22.22 pp`** (`95% CI [−28.33, −16.67] pp`) | **`+26.11 pp`** (`95% CI [+20.00, +32.78] pp`) |

*(Scope note: these contrasts strongly support a calibration-offset explanation for the untared routing inversion, though ceiling effects in the sign-only controls prevent claiming exclusivity over all alternative interactions.)*

#### 2d. Cliff-Sensitivity Perturbations & Noise Attenuation Sweeps (`T1`)

- **Tare Perturbation Plateau (`t + δ`, `180` pairs):**
  - Qwen `ring_open_1`: `δ = −0.125, −0.0625, 0, +0.0625, +0.125` → **`99.44%, 99.44%, 99.44%, 99.44%, 99.44%`** (`worst = 99.44%`).
  - OLMo-2 `ring_open_3`: `δ = −0.125, −0.0625, 0, +0.0625, +0.125` → **`100.00%, 99.44%, 99.44%, 99.44%, 99.44%`** (`worst = 99.44%`).
- **Attenuation Curve (`eps ∈ {0, 0.01, 0.05, 0.10, 0.25, 1.00}`, first `60` pairs):**
  - Qwen `nb_live`: `0.0% → 36.7% → 96.7% → 96.7% → 100.0% → 98.3%` (`blind_2d`: `0.0%` at all `eps`; `metric_ratio`: `0.0% → 26.7% → 18.3% → 15.0% → 13.3% → 13.3%`; `reassign_0`: `0.0% → 16.7% → 21.7% → 28.3% → 28.3% → 28.3%`).
  - OLMo-2 `nb_live`: `0.0% → 75.0% → 100.0% → 100.0% → 98.3% → 98.3%` (`blind_2d`: `0.0%` at all `eps`; `metric_ratio`: `0.0% → 5.0% → 15.0% → 13.3% → 11.7% → 11.7%`; `reassign_0`: `0.0% → 16.7% → 26.7% → 26.7% → 28.3% → 28.3%`).

---

### 3. Locked Qwen `chiral_open_3`, Exact `(-x, y, z)` Mirror Audit & `C_test_rep2` Replication

| Metric / Arm (`C_test_ind`, `180` Pairs, `α = 1.25`, `t_dyn = -1.109375`, `D_dyn = 0.890625`) | Both-Correct | Both-Reversed | Exact Acc |
|---|---:|---:|---:|
| **`tared_live`** | **`93.89%`** (`169/180`) | `6.11%` | `93.89%` |
| `hist_untared` (`Δ = +25.00 pp`, `p = 2.84e-14`) | `68.89%` | `2.78%` | `83.06%` |
| `amp_matched_untared` (`Δ = +93.89 pp`, `p = 1.34e-51`) | `0.00%` | `0.00%` | `50.00%` |
| `tared_swap` | `6.11%` | **`93.89%`** | `6.11%` |
| `tared_sign_only` / `untared_sign_only` | `94.44%` / `0.00%` | `5.56%` / `0.00%` | `94.44%` / `50.00%` |
| `tared_mag_shuf` | `93.33%` | `5.56%` | `93.89%` |
| `tared_e3_mirror_blind` (`Δ = +84.44 pp`, `p = 1.34e-43`) | `9.44%` | `11.67%` | `48.89%` |
| `tared_blind_2d` / `tare_only_dyn` / `unpatched` | `0.00%` | `0.00%` | `50.00%` |
| `tared_reassign_0..3` (`1,440/1,440` exact GPU=CPU text & TIDs, `9,999`-perm `p = 0.0001`) | `21.11%–28.89%` | `21.11%–33.33%` | `43.89%–53.89%` |

- **Exact `(-x, y, z)` Mirror Audit (`C_test_mirror`, `180` pairs):**
  - `tared_chiral_live`: **`93.89%` both-correct** on reflected enantiomers, with **`0.00%` identical text and `0.00%` identical token IDs** between original and mirror (`180/180` flipped!).
  - `tared_e3_mirror_blind` & `tared_blind_2d`: **`100.0%` exact text AND `100.0%` exact token-ID identity** (`180/180`) between original and mirror (`blind_mirror_identity_exact_100 = True`, `0.00%` both-correct).
- **Second-Seed Conformer Replication (`C_test_rep2`, `60` pairs, completely independent RDKit seed):**
  - `tared_chiral_live`: **`100.0%` pair verdict agreement (`60/60`)**, **`100.0%` molecule verdict agreement (`120/120`)**, **`100.0%` partner dose-diff sign agreement (`60/60`)**, **`97.50%` exact text & token-ID agreement (`117/120`)** (`93.33%` seed-1 vs `93.33%` seed-2 both-correct).
  - `tared_e3_mirror_blind`: `45.00%` sign agreement, `80.00%` molecule verdict agreement, `70.83%` text/TID agreement (`11.67%` vs `8.33%` both-correct).
- **Tare Perturbation & Attenuation (`chiral_open_3`):**
  - `t ± 0.0625, ± 0.125`: `chiral_live` stays at **`93.89%–94.44%`**; `e3_mirror_blind` stays at **`8.33%–12.22%`**.
  - Attenuation `eps = 0 → 0.01 → 0.05 → 0.10 → 0.25 → 1.00`: `chiral_live` rises `0.0% → 3.3% → 88.3% → 86.7% → 95.0% → 93.3%`; `e3_mirror_blind` stays `0.0% → 13.3% → 11.7% → 16.7% → 10.0% → 11.7%`.

---

### 4. Descriptive Prompt Generalization (`T2`, `T3`, Secondary) & Viewpoint Reversal (`T4`)

#### 4a. `T2` Descriptive New Ring Prompts (`UNAVAILABLE`, `0/4` Qualified) & Secondary OLMo-2 `ring_direct_2`

| Model & Prompt | Unpatched | `hist_untared` | `generic_old_tare` | `generic_old_tare` Lexical Both-Correct | Notes |
|---|---:|---:|---:|---:|---|
| Qwen `ring_t2_0..3` | `0.00%` | `0.00%` | `0.00%–0.56%` | `0.00%–0.56%` | `0/4` functional on Qwen (`t2_0`: `18.89%` rev under old tare) |
| OLMo-2 `ring_t2_0` | `0.00%` | `0.00%` | **`85.56%`** | `85.56%` | Old tare partially rescued (`cov = 92.5%`); `blind_2d = 0.00%` |
| OLMo-2 `ring_t2_1` | `0.00%` | `0.00%` | `0.00%` | **`98.89%`** | Bare `" cis to each other."` / `" trans to each other."` (`hist` lex `91.11%`) |
| OLMo-2 `ring_t2_2` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0%` strict coverage & `0%` lexical both-correct (`44.72%` generic / `1.11%` hist lexical coverage: `161/360` generic lexical verdicts) |
| OLMo-2 `ring_t2_3` | `0.00%` | **`98.89%`** | `0.00%` | `0.00%` | Worked untared (`cov = 99.4%`); wrong generic tare broke it |
| **Secondary OLMo-2 `ring_direct_2`** (`t = +0.390625`) | `0.00%` | `98.89%` | **`99.44%`** (`tared_live`) | `99.44%` | Qualified at screen; `tared_swap = 99.44%` rev, `tared_blind_2d = 0.00%` |

*(Per Amendment V1, `T2` shuffled-prompt-tare is `UNAVAILABLE` because `0/4` `T2` prompts qualified for prompt-specific tares.)*

#### 4b. `T3` Descriptive New Chiral Prompts on Qwen (`UNAVAILABLE` for `≥ 3/4` Gate; `2/4` Qualified)

| Prompt (`t_dyn`, `shuf_t`) | Qualified | `hist_untared` | `amp_matched` | `generic_old_tare` (`-1.109`) | `shuffled_prompt_tare` | **`tared_live`** | `tared_swap` (rev) | `tared_e3_blind` | Live Mirror Flips / Blind `100%` ID |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`chiral_t3_0`** (`+0.656`, `+1.047`) | **YES** | `90.56%` | `90.56%` | **`0.00%`** | `92.78%` | **`93.89%`** | `93.89%` | `9.44%` | `179/180` (idx `56` identical) / **`True`** |
| `chiral_t3_1` (`None`, `+0.656`) | NO | `0.00%` | — | `0.00%` | `0.00%` | — | — | — | — |
| `chiral_t3_2` (`None`, `+1.047`) | NO | `0.00%` | — | `0.00%` | `0.00%` | — | — | — | — |
| **`chiral_t3_3`** (`+1.047`, `+0.656`) | **YES** | `76.11%` | `0.56%` | **`0.00%`** | `93.89%` | **`93.89%`** | `93.89%` | `11.67%` | `180/180` / **`True`** |

*(On `chiral_t3_0` and `chiral_t3_3`, exact `(-x, y, z)` mirrored live accuracy was also **`93.89%`** on both prompts; `tared_blind_2d = 0.00%` and `tare_only_dyn = 0.00%` on both. Note that `shuffled_prompt_tare` succeeded at `92.78%` / `93.89%`, showing that matching the positive polarity and broad operating plateau is sufficient rather than pinning an exact fine-grained offset.)*

#### 4c. `T4` Descriptive 3-Depth Viewpoint Reversal (`UNAVAILABLE`, `0/6` Bilateral & `0/6` Literal Text `R/S`)

| Model | Depth (Frac) | `chiral_live` `away` Centered Acc | `chiral_live` `toward` Reversed Acc | Mean `y_c` (`away` / `toward`) | Strict Bilateral Reversal | Raw Margin Reversal | Contingency `partition_sum` |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | `cut14` (`0.500`) | `38.33%` | `57.78%` | `-0.00205 / -0.00149` | `0.00%` | `0.00%` | `1.0` |
| Qwen | `cut18` (`0.643`) | `41.39%` | `65.83%` | `-0.00191 / -0.00298` | `0.00%` | `0.00%` | `1.0` |
| Qwen | `cut21` (`0.750`) | **`93.89%`** | `6.11%` | `+0.02414 / +0.02374` | `0.00%` | `0.00%` | `1.0` |
| OLMo-2 | `cut16` (`0.500`) | `28.33%` | `90.56%` | `-0.00141 / -0.00191` | `0.00%` | `0.00%` | `1.0` |
| OLMo-2 | `cut20` (`0.625`) | **`93.61%`** | `6.67%` | `+0.00570 / +0.00414` | `0.00%` | `0.00%` | `1.0` |
| OLMo-2 | `cut24` (`0.750`) | **`94.44%`** | `6.94%` | `+0.00645 / +0.00441` | `0.00%` | `0.00%` | `1.0` |

*(Pre-run literal textual `R/S` positive control confirmed `0/6` bilateral on both models: Qwen mean `Δ_away = +0.0349`, `Δ_toward = +0.0216`; OLMo-2 `Δ_away = −0.0173`, `Δ_toward = −0.0152`. At the late cuts, `358/360` Qwen `cut21` and `355/360` OLMo-2 `cut24` centered margins share the same sign across `"away"` vs `"toward"`, with `0.00%` strict bilateral reversal.)*

---

### 5. `T5` Continuous Living CLR Switching (`A₁ → C → A₂`, Disjoint `A₁` & `A₂`): `T5a` PASS (`9/9`) · `T5b` FAIL

#### 5a. `T5a` Mechanistic Certification (`PASS` — `9/9` Checks)

- **Disjoint switchback:** `a2_mode = disjoint_A1_A2` (`60` acyclic `E/Z` alkene pairs `A₁` → `120` chiral pairs `C` → `60` disjoint acyclic `E/Z` alkene pairs `A₂`, evaluated on held-out `B_test` saturated rings in Phases 1 & 3 and held-out `C_test_ind` chiral enantiomers in Phase 2). Exact state handoff (`0` resets), fixed environment-specific `L_ref = L_env(1)`, horizon `T = 128.0` per phase (`max_budget_err = 1.33e-15`, `min_amp = 0.018004`, `refine_dx_inf ≤ 1.35e-3`, `refine_dF ≤ 2.83e-6` with measured max `2.8205e-6`).
- **Reversible channel specialization trajectory (`[w_global, w_metric, w_normal, w_chiral]`, `lam_eff`):**
  - Phase 1 (`A₁`, acyclic alkenes → held-out `B_test` rings): `[0.0755, 0.0334, 0.8015, 0.0896]`, `lam_eff = 0.02946`, `F_final = +2.5571`, **`delta_F_within = +2.5572`** (`+2.557184`)
  - Phase 2 (`C`, chiral → held-out `C_test_ind` chiral): `[0.1412, 0.0928, 0.5926, 0.1735]`, `lam_eff = 0.12711`, `F_final = −0.0252`, **`delta_F_within = +0.0375`** (`+0.037507`; `w_chiral +0.0838`, `w_normal −0.2089`)
  - Phase 3 (`A₂`, disjoint acyclic alkenes → held-out `B_test` rings): `[0.0509, 0.1338, 0.7248, 0.0905]`, `lam_eff = 0.00908`, `F_final = +3.2586`, **`delta_F_within = +0.6360`** (`+0.635989`; `w_normal +0.1322`, `w_chiral −0.0829`)

#### 5b. `T5b` CPU Continuous Precision (Exact 6-Decimal Arm Rankings & Paired Componentwise Win Tests)

Mandatory confirmatory baselines (`TARE3D_AMENDMENT_V1.md`): **`prev_env_frozen`**, **`static_uniform`**, **`static_live_lambda_matched`**, **`shuffled_cal`**. All 5 diagnostic/oracle comparators reported alongside.

| Arm (Ranked by Phase 2 CPU MSE) | Phase 1 (`A₁`) MSE (`pair_acc`) | Phase 2 (`C`) MSE (`pair_acc`) | Phase 2 `living_clr_cont` vs Arm (`ΔMSE`, 95% CI, Wins, `p`) | Phase 3 (`A₂`) MSE (`pair_acc`) | Phase 3 `living_clr_cont` vs Arm (`ΔMSE`, 95% CI, Wins, `p`) |
|---|---:|---:|---|---:|---|
| `kta_static` (diag) | `0.031963` (`100.0%`) | `0.237492` (`94.44%`) | `-0.011682` (`[-0.025046, +0.001711]`, `65/180`, `p=1.0`) | `0.031964` (`100.0%`) | `-0.000002` (`[-0.000018, +0.000017]`, `48/180`, `p=1.0`) |
| **`prev_env_frozen` (MANDATORY)** | `0.038247` (`100.0%`) | `0.244093` (`94.44%`) | **`-0.005082`** (`[-0.011925, +0.001406]`, `80/180`, **`p=1.0`**) | `0.032295` (`100.0%`) | **`+0.000330`** (`[+0.000283, +0.000378]`, `179/180`, **`p=1.18e-52`**) |
| `availability_matched_static` (diag) | `0.032034` (`100.0%`) | `0.245819` (`94.44%`) | `-0.003355` (`[-0.008928, +0.002073]`, `90/180`, `p=1.0`) | `0.032050` (`100.0%`) | `+0.000085` (`[+0.000043, +0.000123]`, `161/180`, `p=1.61e-29`) |
| **`static_live_lambda_matched` (MANDATORY)** | `0.032088` (`100.0%`) | `0.247271` (`94.44%`) | **`-0.001903`** (`[-0.004921, +0.001043]`, `90/180`, **`p=1.0`**) | `0.032077` (`100.0%`) | **`+0.000112`** (`[+0.000067, +0.000155]`, `163/180`, **`p=2.05e-31`**) |
| **`living_clr_cont` (LIVE)** | **`0.031966`** (`100.0%`) | **`0.249174`** (`93.89%`) | — | **`0.031965`** (`100.0%`) | — |
| `shadow_initial_gradient` (diag) | `0.031925` (`100.0%`) | `0.254496` (`93.89%`) | `+0.005322` (`[-0.000176, +0.010832]`, `123/180`, `p=4.85e-7`) | `0.031954` (`100.0%`) | `-0.000011` (`[-0.000028, +0.000011]`, `38/180`, `p=1.0`) |
| `direct_single_channel` (oracle) | `0.031898` (`100.0%`) | `0.260990` (`93.89%`) | `+0.011816` (`[+0.001175, +0.022834]`, `125/180`, `p=9.59e-8`) | `0.031930` (`100.0%`) | `-0.000035` (`[-0.000057, -0.000007]`, `28/180`, `p=1.0`) |
| `restarted_living_clr` (diag) | `0.031966` (`100.0%`) | `0.263366` (`93.89%`) | `+0.014192` (`[+0.002017, +0.026515]`, `130/180`, `p=1.07e-9`) | `0.031967` (`100.0%`) | `+0.000001` (`[+0.000001, +0.000003]`, `130/180`, `p=1.07e-9`) |
| **`static_uniform` (MANDATORY)** | `0.038247` (`100.0%`) | `0.264045` (`93.89%`) | **`+0.014871`** (`[+0.002594, +0.027747]`, `131/180`, **`p=4.01e-10`**) | `0.038395` (`100.0%`) | **`+0.006430`** (`[+0.005716, +0.007150]`, `179/180`, **`p=1.18e-52`**) |
| **`shuffled_cal` (MANDATORY)** | `0.760350` (`100.0%`) | `0.826091` (`92.22%`) | **`+0.576917`** (`[+0.488997, +0.652407]`, `169/180`, **`p=8.22e-38`**) | `0.995986` (`73.89%`) | **`+0.964021`** (`[+0.951491, +0.974773]`, `180/180`, **`p=6.53e-55`**) |

- **Integrated Transient Regret over `[0, 128]` (per R2 P2 reporting note; 95% CIs computed from the locked per-component trapezoidal MSE reductions via `tare3d_analyze.component_bootstrap_ci` with `10,000` draws and explicit seed tag `T5cpu_tr:<phase>:<comparator>`):**
  - Phase 1 (`A₁`, tag `T5cpu_tr:phase1_A1:prev_env_frozen`): `living_clr_cont` time-avg MSE `0.032047` vs `prev_env_frozen` `0.038247` (`mean_red = +0.006201`, 95% CI `[+0.005568, +0.006845]`, `179/180` wins, `p = 1.18e-52`).
  - Phase 2 (`C`): `living_clr_cont` time-avg MSE `0.246550` vs `restarted_living_clr` `0.263596` (tag `T5cpu_tr:phase2_C:restarted_living_clr`: **`mean_red = +0.017047`, 95% CI `[+0.002067, +0.032447]`**, `129/180` wins, `p = 2.77e-9`); vs `prev_env_frozen` `0.244093` (tag `T5cpu_tr:phase2_C:prev_env_frozen`: `mean_red = −0.002457`, 95% CI `[−0.005953, +0.000926]`, `79/180` wins, `p = 1.0`).
  - Phase 3 (`A₂`): `living_clr_cont` time-avg MSE `0.031988` vs `restarted_living_clr` `0.032046` (tag `T5cpu_tr:phase3_A2:restarted_living_clr`: **`mean_red = +0.000058`, 95% CI `[+0.000051, +0.000064]`**, `179/180` wins, `p = 1.18e-52`); vs `prev_env_frozen` `0.032295` (tag `T5cpu_tr:phase3_A2:prev_env_frozen`: **`mean_red = +0.000307`, 95% CI `[+0.000261, +0.000353]`**, `179/180` wins, `p = 1.18e-52`).

#### 5c. `T5b` Downstream Tared Speech Endpoints (All `10` Arms Across All `3` Endpoints)

| Arm | Phase 2 (`C`) Qwen `chiral_open_3` Both-Correct (`p` vs live) | Phase 3 (`A₂`) Qwen `ring_open_1` Both-Correct (`p` vs live) | Phase 3 (`A₂`) OLMo-2 `ring_open_3` Both-Correct (`p` vs live) |
|---|---:|---:|---:|
| **`living_clr_cont` (LIVE)** | **`94.44%`** (`170/180`) | **`99.44%`** (`179/180`) | **`99.44%`** (`179/180`) |
| **`prev_env_frozen` (MANDATORY)** | `94.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) |
| **`static_live_lambda_matched` (MANDATORY)** | `94.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) |
| **`static_uniform` (MANDATORY)** | `93.89%` (`+0.56 pp`, `p = 0.50`) | `99.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) |
| **`shuffled_cal` (MANDATORY)** | `92.22%` (`+2.22 pp`, `p = 0.0625`)* | **`13.89%`** (`+85.56 pp`, `p = 4.38e-47`) | **`14.44%`** (`+85.00 pp`, `p = 8.76e-47`) |
| `availability_matched_static` (diag) | `94.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) |
| `kta_static` (diag) | `94.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) |
| `direct_single_channel` (oracle) | `93.89%` (`+0.56 pp`, `p = 0.50`) | `99.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) |
| `restarted_living_clr` (diag) | `93.89%` (`+0.56 pp`, `p = 0.50`) | `99.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) |
| `shadow_initial_gradient` (diag) | `93.89%` (`+0.56 pp`, `p = 0.50`) | `99.44%` (`0.00 pp`, `p = 1.0`) | `99.44%` (`0.00 pp`, `p = 1.0`) |

*\*Mechanistic note on `phase2_C shuffled_cal`:* The deterministic pair-sign shuffle on `120` chiral pairs produced `67` positive vs `53` negative multipliers (`sum(flips) = +14`, `+11.67%` residual sign imbalance), shrinking raw readout RMS `6.78×` (`c_rms = 0.115045` vs `0.779510` for `living_clr_cont`) and driving catastrophic CPU MSE (`0.826091` vs `0.249174`, `p = 8.22e-38`). On calibration data the chiral channel has numerical rank `17` with its leading component capturing `59.73%` of standardized channel energy; unit-RMS normalization (`pred / c_rms`) rescaled the weak residual back to unit amplitude, consistent with the observed `92.22%` speech both-correct / CPU pair-order accuracy (`92.78%` CPU molecule sign accuracy; `93.06%` speech molecule exact accuracy), though isolating that imbalance as the exclusive cause would require an additional balanced-shuffle control. On Phase 3 (`sum(flips) = 0`, `c_rms = 0.024177`), `shuffled_cal` collapsed cleanly to `13.89%` (Qwen) and `14.44%` (OLMo-2).

---

### 6. Custody & SHA-256 Receipts (`results/molecular_3d_reconstructed/tare3d01/receipts.sha256`)

| Artifact | Verified SHA-256 |
|---|---|
| `results/molecular_3d_reconstructed/tare3d01/tare_screen_receipt.json` | `bbf760788633a3f13b0e86ecb323ba8532813234f744f26ce84812be40508ea8` |
| `results/molecular_3d_reconstructed/tare3d01/m3d22_superseded_r1_r3_recovered.json.gz` | `2d31bc2a598eac47f989a0568077503fd7b6203b28328bc2fe64620aff0ac35b` |
| `results/molecular_3d_reconstructed/tare3d01/m2d_l20_excl.json.gz` | `855c0465f6f139f5e371fd542c3a820c811712cbad10c7fde84d290664111523` |
| `results/molecular_3d_reconstructed/tare3d01/cohort_bundle.npz` | `660ba91dde3e115f59d49d3d31d01982d3e66e1fcfa07c6be114672cfabaf51c` |
| `results/molecular_3d_reconstructed/tare3d01/cohort_lock.json` | `30e39f99600707004572aefe8bbcee4b60c55dfc2d38f958c873dd0104946513` |
| `results/molecular_3d_reconstructed/tare3d01/doses_bundle.npz` | `0e913545e62b8cb5c8c1bdf383843446cdc32d4b17c2541edb779d7966081699` |
| `results/molecular_3d_reconstructed/tare3d01/doses_lock.json` | `e4e86170d1c819bd5db86d51b0b58fd60ac9255aae679b698ad40bbc8f7c2662` |
| `results/molecular_3d_reconstructed/tare3d01/raw/gpu_meta.json` | `8b8109e9e8c93b8e75ec891fc2eb3d26632581fe50b6a8cb82ad92a8d43f5345` |
| `results/molecular_3d_reconstructed/tare3d01/raw/transcripts_qwen.json` | `72cbceeb1996956d0142de2ed6b45a34a42c71c569131539f6328833d50b0a2a` |
| `results/molecular_3d_reconstructed/tare3d01/raw/transcripts_olmo2.json` | `905dd5419b3bf8fca922f701c7e2da44c34224ff65ab02b77d5838a02d81b4bd` |
| `results/molecular_3d_reconstructed/tare3d01/raw/raw_gpu_qwen.npz` | `d2fa7db95079112da80d284113ba64c015a94251a9c25bbf86e06f6d20c45ad7` |
| `results/molecular_3d_reconstructed/tare3d01/raw/raw_gpu_olmo2.npz` | `f6a805468fbc0483c589ba6e23542d00e3f907092a6d318601ea83ea201ae85e` |
| `results/molecular_3d_reconstructed/tare3d01/summary.json` | `0dd2df480c0efc67203269d4f270b23aee19457f8295a3c6cd94aa5757770f7b` |
| `results/molecular_3d_reconstructed/tare3d01/comparison.html` | `b7df49f472fd3343f0407240e9e0107c4cce1c766fbbbb1eb5c4089d2ef31f4e` |
