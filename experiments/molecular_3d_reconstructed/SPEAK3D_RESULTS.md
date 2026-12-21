# M3D-25 (`speak3d01`) — Audited Results Report

**Title:** Three-Dimensional Closed-Loop Free Generation & Mirror-Handedness Steering in Instruction-Tuned Dual-7B Language Models  
**Evidence Tier:** `PRELIMINARY / EXPLORATORY` (all empirical outcomes); `PROVEN (Lean 4)` applies strictly to the `9/9` formal declarations in `experiments/molecular_3d_reconstructed/lean/Speak3DClosure.lean` under their stated mathematical premises.  
**Independent Audits:** Stage-1 Co-Design (`PROCEED WITH CORRECTIONS`), Pre-Run R1 (`REVISE BEFORE COMMIT 2`, `2 P0 / 5 P1` resolved cleanly), Pre-Run R2 (`APPROVE FOR COMMIT 2`, `0 P0 / 0 P1`), Post-Run (`PASS FOR COMMIT 3`, `0 P0 / 0 P1`, `181/181` arm scores & `56/56` primary checks independently recomputed).

---

## Story Emerging from the Data

We tested whether pure three-dimensional molecular geometry — measured directly from atomic coordinates with zero neural networks, zero model training, and zero chemical stereochemistry labels — can continuously steer two frozen seven-billion-parameter chat language models to speak accurately about 3D molecular shape and mirror-image handedness in their own words. Specifically, we asked two bold questions on hundreds of structurally fresh molecules never seen in any earlier study: first, can a geometric shape signal calibrated solely on flat, open-chain molecules transfer without recalibration to make language models describe puckered five- and six-membered rings? Second, can an orientation-sensitive geometric signal make a frozen language model freely speak clockwise versus counterclockwise mirror handedness while mirror-blind controls stay completely locked in place?

The results came back **strongly positive on four of the five testable confirmatory gates, with one instructive miss and clear mechanistic boundaries**. Both language models read our zero-recalibration ring geometry nearly flawlessly in wording-blind forced-choice comparisons across diverse paraphrases, and one model freely generated clean same-side versus opposite-side direct ring answers almost every time. Most notably, on the mirror-handedness test, the stronger model freely wrote natural clockwise versus counterclockwise explanations with high accuracy, flipped cleanly when the physical signal was inverted, and produced bit-for-bit identical transcripts on exact mirror-image pairs whenever a mirror-blind control was fed in instead. At the same time, the joint open-prose ring gate failed overall because one model missed its strict absolute threshold on puckered six-membered rings even though it beat every control, unscreened free-generation phrasings failed to flip reliably at a fixed steering strength, and the reversed-viewpoint invariance gate had already been ruled unavailable before touching a single molecule.

Mechanically, the data reveals three crisp lessons about how continuous physical geometry couples into language generation. First, the joint open-prose ring miss reflects an interplay between molecular amplitude and a model's default prose habit: our ring geometry got every single molecule's direction right, and feeding a unit-strength sign signal flipped every pair cleanly in both models, whereas the continuous signal calibrated on flat chains arrived slightly weaker on puckered six-membered rings and fell into a transition region just short of one model's steep tipping point against its default phrasing. Second, token-by-token dynamic routing behaved very differently across models: it gave a huge advantage on the model whose prose unfolded across multi-word clauses, yet a matched constant direction actually outperformed dynamic routing on the other model's open ring prompt where the key spatial word came immediately on the first token. Third, on the secondary living-lattice comparison, our self-adjusting coherence cavity automatically discovered the right geometric channel without manual feature picking, achieved the lowest molecular squared error on mirror handedness, and beat an under-regularized static baseline in chiral free generation — while showing no detected downstream accuracy advantage over well-regularized static or direct single-channel comparators across the remaining language-model arms.

Together, these findings show that exact 3D geometric invariants — including mirror-odd handedness — genuinely map into fluent, closed-loop speech inside frozen language models, while pinpointing the exact engineering bottleneck for the next study: calibrating steering strength and prompt-prior neutralization on fresh molecules so continuous geometric amplitudes reliably clear open-prose tipping points across varied phrasings without relying on prompt-specific screening.

---

## Technical Details & Receipts

### 1. Custody Chain & Verification

| Stage | Commit SHA (`platonic-manifolds/main`) | Summary |
|---|---|---|
| Commit 1a | `3a6e90847ddb57737bbce01ef57e4f818f0b7ea8` | Locked screen protocol, hardened parsers (`speak3d_parser.py`), prompt inventory, screen driver |
| Commit 1b | `e78dd66edff09ff9919e3c7219cd3552231e6c25` | Archived molecule-blind `oracle_screen_receipt.json`, `lean/Speak3DClosure.lean` (`9/9`, `0 sorry`), Holm-6 protocol |
| Commit 2 | `c9d5240b6f892533ce7b23ad56b4d9efa59fd1b1` | Astra R1/R2-approved AMEND-V1 code, `36,013`-molecule exclusion ref (incl. L18+L19B), exact `rdCIPLabeler` cohorts (`540` pairs), outcome-blind `doses_bundle.npz` (42 arrays) |
| Commit 2b | `35f59d96c9c427edfa2226b0ac82e17bde6e7141` | Pre-scoring CUDA BF16 preflight calibration ONLY (`B=1` FC routing slice -> `0.0` tail diff; unhooked BF16 cache noise floor); zero changes to molecules, doses, prompts, parsers, or scoring |
| Execution | `NVIDIA L4`, `torch 2.14.1+cu130`, `transformers 5.24.1` | Full dual-7B BF16 evaluation (`Qwen2.5-7B-Instruct` `cut21` `2657.5s` + `OLMo-2-1124-7B-Instruct` `cut24` `1993.4s`) |
| Verification | Byte-exact `-B -O --verify` & `11/11` SHA-256 OK | Independently recomputed (`181/181` arms, `56/56` primary checks, `56/56` replicate reassignment contrasts, `45/45` living CIs) by Astra (`PASS FOR COMMIT 3`, `0 P0 / 0 P1`) |

**Preflight Integrity Qualification:** Across all 4 `(model, domain)` pairs, `zero_alpha_err = 0.0`, `pre_assist_err = 0.0`, `header_w_max = 0.0`, `fc_batch_precut_spread = 0.0`, `fc_tail_vs_full_max_diff = 0.0`, unpatched FC `max_tile_spread = 0.0`, and `const_online_max_norm_err <= 9.54e-7`. On 60-row 10-step cached-vs-uncached free-gen parity, `OLMo-2-Instruct` recorded `0/60` raw mismatches across all modes (`base_unhooked_cache_logit_diff = 0.1875–0.2500`), whereas `Qwen-Instruct` recorded `0/60` non-tie mismatches (`step1_logit_diff = 0.375–0.4375` vs native unhooked `0.28125–0.375`) with raw BF16 near-tie token flips of `10/60` dyn & `10/60` const on rings and `10/60` dyn & `20/60` const on chirality; unconditional bit-exact GPU cache parity is therefore not claimed for Qwen BF16.

### 2. Confirmatory Holm-6 Gate Outcomes (`m = 6` Preserved)

| Gate | Description | Eligible Recipients | Primary Metric (`95%` Boot CI) | Swap | Blind 2D / E(3) Null | Reassign Mean / Range | `p_raw` | `p_holm` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **G1** | Zero-Recal Ring Open Free Gen (`A_cal -> B_test`) | Qwen ∧ OLMo-2 | Qwen `bc=0.2333 [0.1722, 0.2944]`, `ex=0.6167`<br>OLMo-2 `bc=0.6556 [0.5833, 0.7222]`, `ex=0.8278` | Q `pd=0.3278`<br>O `pd=0.0806` | `bc=0.0000` (both)<br>`metric_ratio`: `0.0611 / 0.0500` | Q `bc=0.067–0.094`<br>O `bc=0.139–0.244` | `1.0000` *(O: `0.000142`)* | `1.0000` | **FAIL** |
| **G2** | Zero-Recal Ring Direct Free Gen (`A_cal -> B_test`) | OLMo-2 only | `bc=0.9889 [0.9722, 1.0000]`<br>`ex=0.9944`, `pd=0.9944` | `pd=0.0278` | `blind_2d bc=0.0000`<br>`metric_ratio bc=0.0333` | `bc=0.222–0.278` | `0.0001` | **`0.0006`** | **PASS** |
| **G3** | Zero-Recal Ring Wording-Blind FC (`8` slots) | Qwen ∧ OLMo-2 | Qwen `I=0.9993 [0.9979, 1.0000]`, `P=1.0000` (`8/8`)<br>OLMo-2 `I=1.0000 [1.0000, 1.0000]`, `P=1.0000` (`8/8`) | Q `I=0.0003`<br>O `I=0.0000` | `blind_2d I=0.5000`<br>`metric_ratio I=0.5229 / 0.5219` | Q `I=0.477–0.522`<br>O `I=0.478–0.522` | `0.0001` | **`0.0006`** | **PASS** |
| **G4** | Chiral `(R)/(S)` Wording-Blind FC (`6` slots, `C_test_ind`) | Qwen only | `I=0.9023 [0.8657, 0.9347]`<br>`P=0.9333 [0.8954, 0.9667]` (`6/6`) | `I=0.0954`<br>`P=0.0676` | `blind_2d I=0.5000`<br>`e3_mirror_blind I=0.5139` *(exact mirror diff `0.0`)* | `I=0.486–0.501` | `0.0001` | **`0.0006`** | **PASS** |
| **G5** | Chiral `(R)/(S)` Open Semantic Free Gen (`C_test_ind`) | Qwen only | `bc=0.8056 [0.7444, 0.8611]`<br>`ex=0.8806`, `pd=0.8806` (`100%` parsed, `0%` conflict) | `pd=0.1250` | `blind_2d bc=0.0000`<br>`e3_mirror_blind bc=0.1000` *(exact mirror `100%` identical)* | `bc=0.200–0.233` | `0.0001` | **`0.0006`** | **PASS** |
| **G6** | Reversed-Viewpoint Invariance (`away` vs `toward`) | None (screen `0/12`) | Diagnostic Qwen: `away c=+0.0251`, `toward c=+0.0246`, joint correct-sign `0.7977`, strict raw reversal `0.0000` | — | — | — | `1.0000` | `1.0000` | **UNAVAILABLE** |

*Reassignment inference note:* All 56 per-replicate single-realization sign-flip contrasts (`r = 0..3`) also reached `p = 0.0001` on `G1`–`G5`; as documented in `SPEAK3D_AMENDMENT_V1.md` §6, reassignment sign-flip tests remain assumption-dependent paired contrasts. Secondary parser sensitivity flags across all transcripts were `0` spaced `"counter clockwise"` and `0` trailing negations.

### 3. Dynamic Routing vs Norm-Matched Constant Direction (`max_norm_err <= 9.54e-7`)

| Endpoint | `dyn_post_only` | `const_post_only` | `dyn - const` | 95% Bootstrap CI |
|---|---:|---:|---:|---|
| Qwen `G1` (`ring_open`, `bc`) | `0.2333` | `0.0000` | **`+23.33 pp`** | `[+17.22, +30.00]` |
| OLMo-2 `G1` (`ring_open`, `bc`) | `0.6556` | **`0.9667`** | **`-31.11 pp`** | `[-37.78, -24.44]` |
| OLMo-2 `G2` (`ring_direct`, `bc`) | `0.9889` | `0.9889` | `0.00 pp` | `[0.00, 0.00]` |
| Qwen `G3` / OLMo-2 `G3` (`ring_fc`, `I`) | `0.9993 / 1.0000` | `0.9993 / 1.0000` | `0.00 pp` | `[0.00, 0.00]` |
| Qwen `G4` (`chiral_fc_ind`, `I`) | `0.9023` | `0.8736` | **`+2.87 pp`** | `[+1.71, +3.98]` |
| Qwen `G5` (`chiral_open_ind`, `bc`) | **`0.8056`** | `0.0556` | **`+75.00 pp`** | `[+68.33, +81.11]` |

### 4. Post-Hoc Mechanistic Diagnostics (`G1` Transition Region, Unscreened Paraphrases & Diagnostics)

- **`G1` Ring Dose-Magnitude Transition Region (Post-Hoc):** `normal_bundle_resolvent` (`A_cal -> B_test`) achieved `1.0000` molecular sign accuracy (`sign_only` `bc = 1.0000` on BOTH Qwen and OLMo-2; `local_plane` `bc = 0.9278` on BOTH; `mag_shuf` `bc = 0.2333` Qwen / `0.6556` OLMo-2). Mean `nb_live` `cis` doses by ring cell were `-0.987` (`r5_d1`), `-0.980` (`r5_d2`), `-0.809` (`r6_d1`), `-0.864` (`r6_d2`), `-0.710` (`r6_d3`). On Qwen `ring_open` (`alpha = 0.75`), `41/75` `cis` molecules stronger than `-0.97` flipped to `"same side"` versus `1/105` weaker molecules (OLMo-2: `36/36` on both 5-ring cells vs `21/36`, `17/36`, `8/36` on 6-ring cells). This supports a post-hoc transition region without proving a deterministic threshold or establishing chair puckering as the sole cause absent a prospective scaling test.
- **Unscreened Paraphrase Transfer (Honest Null):** `Qwen ring_open_unscreened` `bc = 0.0500`, `OLMo-2 ring_open_unscreened` `bc = 0.0000` (`pd = 0.7500`, `conflict_neg = 0.494`), `OLMo-2 ring_direct_unscreened` `bc = 0.0000`, `Qwen chiral_open_unscreened` `bc = 0.0000`.
- **Non-Gating Cross-Model Diagnostics:** `OLMo-2 chiral_fc_ind` reached `I = 0.7884, P = 0.8481` (`swap = 0.2116`, `e3_mirror_blind = 0.5218`); `OLMo-2 chiral_open_ind`, `Qwen ring_direct`, and `Qwen chiral_direct_diag` remained at `bc = 0.0000`, matching their molecule-blind screen exclusions.

### 5. Secondary Living Scale-Invariant CLR (`dK/dt != 0`) vs Static Ladder

| Arm | Ring Mol MSE (`A_cal -> B_test`) | Ring Qwen/OLMo FC (`I`) | Ring OLMo Open (`bc`) | Chiral Mol MSE (`C_cal -> C_test`) | Chiral Qwen FC (`I`) | Chiral Qwen Open (`bc`) |
|---|---:|---:|---:|---:|---:|---:|
| **`living_clr`** (`dK/dt != 0`) | `0.02863547` *(4th)* | `0.9997 / 0.9997` | `0.6500` | **`0.23181053` *(1st)*** | `0.9051` | `0.7667` |
| `static_uniform` (`lam = 1.0`) | `0.03582859` | `0.9993 / 1.0000` | `0.6500` | `0.23332920` | `0.8977` | `0.7944` |
| `static_live_lambda_matched` | `0.02886859` | `0.9993 / 1.0000` | `0.6444` | `0.23236154` | `0.9032` | `0.7556` |
| `static_loocv_uniform` | `0.02867879` | `0.9997 / 1.0000` | `0.6500` | `0.27829248` *(lam=0.020)* | `0.9060` | `0.6944` |
| `kta_static` | `0.02861862` *(3rd)* | `0.9990 / 1.0000` | `0.6500` | `0.23549399` | `0.9028` | `0.8000` |
| `shadow_initial_gradient` | `0.02857744` *(2nd)* | `0.9990 / 1.0000` | `0.6556` | `0.23578090` | `0.9005` | `0.8056` |
| `direct_single_channel` | **`0.02856860` *(1st)*** | `0.9993 / 0.9997` | — *(`nb_live`: `0.6556`)* | `0.25380584` | `0.9005` | — *(`chiral_live`: `0.8056`)* |
| `shuffled_cal` *(neg ctrl)* | `1.0647` | `0.3715 / 0.3715` | — | `0.9679` | `0.5657` | — |
| `permuted_final_weights` *(neg ctrl)* | `0.0305` | `0.9997 / 1.0000` | — | `0.2328` | `0.8958` | — |

On Qwen `chiral_open_ind`, `living_clr` outperformed under-regularized `static_loocv_uniform` (`lam = 0.01995` vs `living_clr` `lam = 0.83995`) by **`+7.22 pp` (`95% CI [+0.56, +13.89]`)**; across all other 44 living-vs-control bootstrap intervals, the 95% CIs included zero (no detected downstream advantage over well-regularized static/KTA/single-channel baselines).

### 6. Cryptographic SHA-256 Receipts (`11/11` Verified)

- `results/molecular_3d_reconstructed/speak3d01/oracle_screen_receipt.json`: `b5796d8ccf6e3d75c1bf4a2ba6571520b093e621886c4c6931f99625d802103a`
- `results/molecular_3d_reconstructed/speak3d01/cohort_lock.json`: `b42c4a39a6ed88dc67c92fc727f2a0c87e7ad4237d0cf34cb572e375e2e6b026`
- `results/molecular_3d_reconstructed/speak3d01/cohort_bundle.npz`: `1b4e500c14911adcfdaae68d2c58eed7407e4974e6b4ec0ae4f2491f98d4f4e3`
- `results/molecular_3d_reconstructed/speak3d01/doses_lock.json`: `16bad6a659cbc8a1ce8a58dca49d466f6abbed1574a558a05364d560f50d3d47`
- `results/molecular_3d_reconstructed/speak3d01/doses_bundle.npz`: `2ae539a8ec3c04127e5c66efa703bda24a0495737174bffb93d5ed0f54242c86`
- `results/molecular_3d_reconstructed/speak3d01/raw/gpu_meta.json`: `f1d42066e09eeb90822df20ae8bb4315826b4c9d16051dcefd58e9953dbef713`
- `results/molecular_3d_reconstructed/speak3d01/raw/raw_gpu_qwen.npz`: `3aadcf1f95aecfb3a55332cfe46e60a9b710822df614a172822fbde77aa4505b`
- `results/molecular_3d_reconstructed/speak3d01/raw/raw_gpu_olmo2.npz`: `e68d95da35c6a6682928cd14867dc1ebec3c21f897b7aa27321647e8bc1619f1`
- `results/molecular_3d_reconstructed/speak3d01/raw/transcripts_qwen.json`: `a2cb9839646b1c155a328761b82cdb9e06f8864ace4ea4b5e011ef4050b4db76`
- `results/molecular_3d_reconstructed/speak3d01/raw/transcripts_olmo2.json`: `a7a72c0810ab2b2afea272e71fbb553d66e6dfa3aaa2ac18c6e54991942fb801`
- `results/molecular_3d_reconstructed/speak3d01/summary.json`: `83d6f8fc7593dfdc65513cc64a687b2691744b6399aadb655128d4bffa8e8e50`
- `results/molecular_3d_reconstructed/speak3d01/receipts.sha256`: `79dc49c3c6e13cd8c26f33f0083bba13abcf1ccc79e353762aa9c4e5212867e0`
- `experiments/molecular_3d_reconstructed/lean/Speak3DClosure.lean`: `a3674ce9d5e4e0b60c42513d745bbb56566f9ecf2a516639e9c166429895f168`
