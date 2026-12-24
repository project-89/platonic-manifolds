# M3D-26 (`tare3d01`) · Independent Post-Run Audit (`gpt-6.3-astra`, `xhigh`)

- **Auditor:** Independent Read-Only `codex / gpt-6.3-astra` (`reasoningEffort: xhigh`)
- **Target Commit:** `ab1b90a4379d9f59c218723f97db511227966d69` (Commit 3a, parent `90b95c06fd1bc826961a10ac630b7ce03ea078d7`)
- **Verdict:** **Experimental result integrity — `PASS` (`14/14` receipts, byte-exact replay, independent rescoring & Holm-5 verified); Written reporting accuracy — `FAIL` on Commit 3a pending corrections (all 7 discrepancies and 4 interpretation qualifications resolved in Commit 3b).**
- **Note on Path Normalization:** Recorded verbatim from the independent post-run audit with local workstation prefixes normalized to repository-relative paths.

---

## Story Emerging from the Audit

The experiment asked whether correcting a language model’s starting bias could restore its ability to describe molecular geometry, and whether continuous adaptation could improve that ability as the molecular environment changed.

The central result holds up. Correcting the starting bias restored accurate ring descriptions in both models. The adaptive system also changed its internal balance as intended, but those changes did not consistently improve molecular precision or spoken answers. Once the models reliably recognized which way a geometric signal pointed, greater precision often made no difference to their words.

The audit found several mistakes in the written report, including incorrect descriptions of the calibration molecules and incorrect measurements of the system’s improvement during switching. The underlying experimental results remain intact.

I recommend correcting the report before accepting it, preserving the existing experimental record, and testing a more finely graded verbal response in the next study.

## Technical Details & Receipts

### 1. Independent audit verdict

| Audit category | Verdict |
|---|---|
| Experimental result integrity | **PASS** |
| Commit and artifact custody | **PASS** |
| Byte-exact deterministic replay | **PASS** |
| Independent transcript and GPU-array rescoring | **PASS** |
| Holm-5 adjudication | **PASS** |
| T5 trajectory, endpoint inference and speech | **PASS** |
| Integrated transient-regret inference | **PASS**, with exact bootstrap reproduction qualification |
| Written reporting accuracy | **FAIL — corrections required** |
| Evidence tier | `PRELIMINARY / EXPLORATORY` — appropriate |

**Disposition — preserve Commit 3a and its experimental artifacts. Correct the results document before post-run acceptance. No GPU rerun is indicated by these findings.**

Audited repository commit `ab1b90a4379d9f59c218723f97db511227966d69`.

Approved parent commit `90b95c06fd1bc826961a10ac630b7ce03ea078d7`.

### 2. Reporting discrepancies requiring correction

| Location | Independent finding | Required correction |
|---|---|---|
| `experiments/molecular_3d_reconstructed/TARE3D_RESULTS.md:17–25` | The switching calibration environments are described as rings → chirality → rings. Both A cohorts are acyclic E/Z alkene calibration pairs with zero nonaromatic rings. | Describe alkene → chiral → disjoint alkene calibration, with held-out ring evaluation in phases 1 and 3. |
| `experiments/molecular_3d_reconstructed/TARE3D_RESULTS.md:203–205` | Phase 2 capital gain is reported as `+0.5621`. Phase 3 is reported as `+0.6108`. | Replace with **`+0.0375`** and **`+0.6360`**, respectively. Correct the A-cohort descriptions here too. |
| `experiments/molecular_3d_reconstructed/TARE3D_RESULTS.md:165` | OLMo-2 `ring_t2_2` is described as having zero lexical coverage. The generic-tare transcripts contain 161 lexical verdicts among 360 molecules. | Report **44.72% lexical coverage**, 0% strict coverage and 0% lexical both-correct. Historical lexical coverage is 1.11%. |
| `experiments/molecular_3d_reconstructed/TARE3D_RESULTS.md:15` | The opening generalizes exact mirror inversion and conformer replication across the new chiral prompts. `chiral_t3_0` has one identical live mirror pair, index 56, with both outputs `" clockwise."` | Limit exact live inversion and independent-seed replication claims to the endpoints that demonstrated them. `chiral_t3_0` flipped 179/180 pairs. |
| `experiments/molecular_3d_reconstructed/TARE3D_RESULTS.md:14,60` | The previous M3D-25 joint G1 gate failed, but OLMo-2 individually had `p = 0.000142328` and passed its hygiene checks. | Describe rescue of the previously failed **joint gate**, avoiding the implication that both recipients individually failed. |
| `experiments/molecular_3d_reconstructed/TARE3D_RESULTS.md:244` | `92.22%` is the shuffled arm's speech both-correct rate and CPU pair-order accuracy. Its CPU molecule sign accuracy is `92.78%` and speech molecule accuracy is `93.06%`. | Name the measured endpoint precisely. |
| `experiments/molecular_3d_reconstructed/TARE3D_RESULTS.md:265` | The displayed `comparison.html` digest contains 65 hexadecimal characters. | Replace it with the verified digest below. |

The correct comparison page SHA-256 is

```text
b7df49f472fd3343f0407240e9e0107c4cce1c766fbbbb1eb5c4089d2ef31f4e
```

Additional interpretation qualifications are warranted.

- The routing experiment strongly supports a calibration-offset explanation. The claim that it **proves** calibration is the exclusive cause exceeds the evidence, particularly given the near-ceiling sign-only controls.
- The shuffled chiral channel has numerical rank 17 on calibration data. Its leading component explains approximately 59.73% of standardized channel energy. The claim that the channel is effectively one-dimensional needs qualification.
- The report's `refine_dF ≤ 2.82e-6` should use approximately `2.82e-6` or the conservative upper bound `2.83e-6`. The measured maximum is `2.82051094e-6`.
- GPU model, versions and elapsed times are corroborated by the metadata. The stated `23,034 MiB` memory capacity is absent from the archived GPU metadata and could not be independently verified from these receipts.

### 3. Custody and deterministic replay

| Check | Result |
|---|---|
| Exact locked HEAD | PASS |
| Approved parent → results commit scoped Python diff | Empty |
| Lean diff | Empty |
| Cohort bundle and lock diff | Empty |
| Dose bundle and lock diff | Empty |
| Source-manifest pins | 25/25 verified |
| Artifact receipt digests | 14/14 verified |
| Report's printed artifact digests | 13/14 correct |
| Report's five historical commit SHAs | 5/5 correct |
| Held-out-label-excluded dose reconstruction | 47/47 arrays identical |
| Switching state and arm metadata reconstruction | 30/30 identical |
| Structural identities | 600 unique flat structures and 600 unique connectivity keys |
| Exact chiral mirror reconstruction | 180/180 pairs |
| Second-seed conformer reconstruction | 60/60 pairs |
| Workstation path leaks in report and result artifacts | 0 |
| Tracked working-tree changes | 0 |

The checkout contained two pre-existing untracked entries, `atlases/atlas_v2_10b_multidomain` and `uv.lock`. They remained unchanged. The tracked checkout matched the locked commit throughout the audit.

The requested read-only analysis verification completed successfully.

```text
[VERIFY PASS] Byte-exact replay of summary.json, comparison.html, and all receipts.sha256 verified!
```

The verifier was invoked in package-module mode with Python bytecode writes disabled. The existing environment supplied the additional `huggingface_hub` import.

**Primary custody receipts**

| Artifact | SHA-256 |
|---|---|
| `results/molecular_3d_reconstructed/tare3d01/tare_screen_receipt.json` | `bbf760788633a3f13b0e86ecb323ba8532813234f744f26ce84812be40508ea8` |
| `results/molecular_3d_reconstructed/tare3d01/cohort_bundle.npz` | `660ba91dde3e115f59d49d3d31d01982d3e66e1fcfa07c6be114672cfabaf51c` |
| `results/molecular_3d_reconstructed/tare3d01/doses_bundle.npz` | `0e913545e62b8cb5c8c1bdf383843446cdc32d4b17c2541edb779d7966081699` |
| `results/molecular_3d_reconstructed/tare3d01/raw/gpu_meta.json` | `8b8109e9e8c93b8e75ec891fc2eb3d26632581fe50b6a8cb82ad92a8d43f5345` |
| `results/molecular_3d_reconstructed/tare3d01/summary.json` | `0dd2df480c0efc67203269d4f270b23aee19457f8295a3c6cd94aa5757770f7b` |
| `results/molecular_3d_reconstructed/tare3d01/receipts.sha256` | `c9d4e51851dfa5fe6de7534abd3867407901d5d3abda291f1e266afe21088e98` |

Both exact GPU metadata pins match the corresponding disk artifacts.

| Preflight | Qwen | OLMo-2 |
|---|---:|---:|
| Zero-intervention error | 0 | 0 |
| Pre-assistant error | 0 | 0 |
| Dynamic non-tie mismatches | 0/60 | 0/60 |
| Constant non-tie mismatches | 0/60 | 0/60 |
| Forced-choice tail/full difference | 0 | 0 |
| Header intervention | 0 | 0 |
| Dynamic raw mismatches | 10/60 | 0/60 |

Qwen's raw mismatches fall within the predeclared tie qualification. The required invariance checks passed.

### 4. Independent Holm-5 adjudication

I rescored the archived generated text using the locked parser and independently constructed the paired outcomes, exact binomial tails, bounded-mean tests, stratified permutations and Holm adjustment.

| Gate | Raw p | Holm p | Independent verdict |
|---|---:|---:|---|
| T1 | 0.0001 | 0.0005 | **PASS** |
| T2 | 1 | 1 | UNAVAILABLE |
| T3 | 1 | 1 | UNAVAILABLE |
| T4 | 1 | 1 | UNAVAILABLE |
| T5 | 1 | 1 | **FAIL** |

All five slots were retained correctly. The independent verdicts match `results/molecular_3d_reconstructed/tare3d01/summary.json:8516`.

### 5. T1 ring rescue

All values below are independently reconstructed both-correct percentages unless otherwise indicated.

| Arm | Qwen | OLMo-2 |
|---|---:|---:|
| Historical untared | 22.22% | 69.44% |
| Amplitude-matched untared | 22.22% | 69.44% |
| **Tared live** | **99.44%** | **99.44%** |
| Tared live molecule accuracy | 99.72% | 99.72% |
| Swap both-correct | 0.00% | 0.00% |
| Swap both-reversed | 99.44% | 99.44% |
| Local plane | 98.33% | 98.33% |
| Magnitude shuffled | 99.44% | 99.44% |
| Tared sign-only | 99.44% | 99.44% |
| Untared sign-only | 99.44% | 99.44% |
| Metric ratio | 13.89% | 13.33% |
| Blind 2D | 0.00% | 0.00% |
| Tare-only | 0.00% | 0.00% |
| Unpatched | 0.00% | 0.00% |
| Reassignment range | 24.44–27.78% | 24.44–27.78% |

Both live outputs achieved 100% parsing coverage, zero conflicts, zero truncation and zero clipping.

| Confirmatory component | Qwen | OLMo-2 |
|---|---:|---:|
| Gain over matched untared | +77.22 pp | +30.00 pp |
| Exact paired p | 1.43493e-42 | 5.55112e-17 |
| Blind 2D comparison p | 1.30506e-54 | 1.30506e-54 |
| Metric ratio comparison p | 4.37906e-47 | 2.18953e-47 |
| Reversed-pair KL p | 3.18390e-52 | 3.18390e-52 |
| Pooled six-membered ring gain p | 7.88861e-31 | 1.11022e-16 |
| Exact reassignment text correspondence | 1,440/1,440 | 1,440/1,440 |
| Exact reassignment token-ID correspondence | 1,440/1,440 | 1,440/1,440 |
| Stratified permutation exceedances | 0/9,999 | 0/9,999 |

Every required recipient-level statistical component reproduced.

#### Ring cells and puckering

I independently regenerated the ring conformers and selected the rings containing both stereocenters. All 360 Cremer–Pople amplitudes matched the sealed data within `2.22e-16 Å`.

| Cell | Mean Q | Mean absolute signal | Qwen correct pairs | OLMo-2 correct pairs |
|---|---:|---:|---:|---:|
| r5_d1 | 0.3739 | 0.9909 | 19 → 36 | 36 → 36 |
| r5_d2 | 0.3818 | 0.9846 | 14 → 36 | 35 → 36 |
| r6_d1 | 0.6458 | 0.8659 | 4 → 35 | 24 → 35 |
| r6_d2 | 0.6328 | 0.8732 | 1 → 36 | 22 → 36 |
| r6_d3 | 0.6614 | 0.8258 | 2 → 36 | 8 → 36 |
| **Pooled r6** | | | **7 → 107 / 108** | **54 → 107 / 108** |

| Spearman comparison | All rings ρ, p | Six-membered rings ρ, p |
|---|---|---|
| Q versus absolute signal | −0.8339, 8.15e-48 | −0.4476, 1.20e-6 |
| Q versus Qwen rescue | +0.4498, 2.37e-10 | +0.0873, 0.369 |
| Q versus OLMo-2 rescue | +0.6003, 5.25e-19 | +0.4144, 8.25e-6 |

#### Routing and amplitude factorial

| Routing cell | Qwen | OLMo-2 |
|---|---:|---:|
| D0 | 22.22% | 69.44% |
| C0 | 0.00% | 95.56% |
| DD | 99.44% | 99.44% |
| CC | 99.44% | 99.44% |
| DC | 99.44% | 95.56% |
| CD | 99.44% | 98.89% |

The properly centered routing gap is exactly zero on both recipients. The OLMo-2 untared gap is −26.11 percentage points.

| Factorial interaction | Estimate | 95% CI | KL p |
|---|---:|---|---:|
| Qwen | +77.22 pp | [71.11, 83.33] | 1.04408e-6 |
| OLMo-2 | +30.00 pp | [23.33, 36.67] | 0.130986 |

All reported routing contrasts, perturbation curves, attenuation values and factorial intervals reproduced.

### 6. Chiral, generalization and viewpoint diagnostics

#### Locked Qwen chiral endpoint

| Check | Independent result |
|---|---:|
| Live both-correct | 169/180 = 93.89% |
| Historical untared | 124/180 = 68.89% |
| Matched untared | 0/180 |
| Mirror-blind control | 17/180 = 9.44% |
| Mirrored live opposite verdicts | 180/180 |
| Mirror-blind identical text and IDs | 180/180 |
| Blind 2D identical text and IDs | 180/180 |
| Second-seed pair verdict agreement | 60/60 |
| Second-seed molecule verdict agreement | 120/120 |
| Second-seed text and ID agreement | 117/120 |
| Second-seed dose-difference sign agreement | 60/60 |
| Reassignment text and ID correspondence | 1,440/1,440 |

The live mirror results, blind controls, replication, perturbation sweeps and attenuation curves agree with the locked endpoint report.

#### T2 and secondary ring results

| Endpoint | Historical untared | Generic tare or qualified live | Generic lexical |
|---|---:|---:|---:|
| Qwen T2 prompts | 0% | 0–0.56% | 0–0.56% |
| OLMo-2 ring_t2_0 | 0% | 85.56% | 85.56% |
| OLMo-2 ring_t2_1 | 0% | 0% | 98.89% |
| OLMo-2 ring_t2_2 | 0% | 0% | 0% |
| OLMo-2 ring_t2_3 | 98.89% | 0% | 0% |
| OLMo-2 ring_direct_2 | 98.89% | 99.44% | 99.44% |

The strict-versus-lexical distinction is genuine. The lexical **coverage** discrepancy for `ring_t2_2` requires the correction identified above.

#### T3 descriptive prompts

| Prompt | Own offset | Historical | Generic old tare | Shuffled tare | Live | Mirror flips |
|---|---:|---:|---:|---:|---:|---:|
| chiral_t3_0 | +0.65625 | 90.56% | 0% | 92.78% | 93.89% | 179/180 |
| chiral_t3_1 | Unavailable | 0% | 0% | 0% | — | — |
| chiral_t3_2 | Unavailable | 0% | 0% | 0% | — | — |
| chiral_t3_3 | +1.046875 | 76.11% | 0% | 93.89% | 93.89% | 180/180 |

Both qualifying offsets have the opposite sign from the original `−1.109375` offset. Both blind mirror controls achieved exact identity on both qualifying prompts.

The successful shuffled positive offsets also suggest that the sign and broad range of calibration matter. These results do not establish that each exact prompt-specific offset is necessary.

#### T4 raw GPU-array replay

| Model | Cut | Away centered | Toward reversed | Strict bilateral | Raw reversal | Partition |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 14 | 38.33% | 57.78% | 0% | 0% | 1.0 |
| Qwen | 18 | 41.39% | 65.83% | 0% | 0% | 1.0 |
| Qwen | 21 | 93.89% | 6.11% | 0% | 0% | 1.0 |
| OLMo-2 | 16 | 28.33% | 90.56% | 0% | 0% | 1.0 |
| OLMo-2 | 20 | 93.61% | 6.67% | 0% | 0% | 1.0 |
| OLMo-2 | 24 | 94.44% | 6.94% | 0% | 0% | 1.0 |

All 18 model/depth/arm contingency partitions sum to exactly 1.0. The literal-text controls independently reproduce 0/6 bilateral passes on both models.

The report should qualify its claim of identical polarity. At the late cuts, 358/360 Qwen and 355/360 OLMo-2 centered margins share the same sign across viewpoints. The strict reversal endpoint remains exactly zero.

### 7. T5 continuous switching

#### T5a mechanistic certification

**PASS — 9/9 checks.** I independently reconstructed calibration kernels, paired deletion gradients, nominal and refined midpoint trajectories, held-out predictions and integrated component errors.

| Quantity | Phase 1 A₁ | Phase 2 C | Phase 3 A₂ |
|---|---:|---:|---:|
| Calibration pairs | 60 | 120 | 60 |
| Horizon | 128 | 128 | 128 |
| Global weight | 0.07551 | 0.14115 | 0.05088 |
| Metric weight | 0.03337 | 0.09275 | 0.13379 |
| Normal weight | 0.80150 | 0.59263 | 0.72479 |
| Chiral weight | 0.08962 | 0.17346 | 0.09054 |
| Effective regularization | 0.029459 | 0.127109 | 0.009084 |
| Final capital | 2.557134 | −0.025204 | 3.258612 |
| **Within-phase gain** | **2.557184** | **0.037507** | **0.635989** |

The corrected gains are confirmed in both `results/molecular_3d_reconstructed/tare3d01/summary.json:6478` and `results/molecular_3d_reconstructed/tare3d01/summary.json:6945`, as well as the pre-run dose lock.

State carryover was exact. The switchback used `disjoint_A1_A2`. Maximum budget error was `1.33227e-15`, minimum amplitude `0.01800391`, maximum refinement state difference `0.00134664`.

Both directional switch requirements passed.

#### T5b CPU endpoint rankings

All 30 six-decimal MSE values, 30 pair-order accuracy values, 18 displayed endpoint reduction intervals, win counts and adjudicated p-values reproduced.

| Arm | Phase 1 MSE | Phase 2 MSE | Phase 2 live wins, p | Phase 3 MSE | Phase 3 live wins, p |
|---|---:|---:|---|---:|---|
| KTA static | .031963 | .237492 | 65, 1 | .031964 | 48, 1 |
| Previous frozen | .038247 | .244093 | 80, 1 | .032295 | 179, 1.18e-52 |
| Availability static | .032034 | .245819 | 90, 1 | .032050 | 161, 1.61e-29 |
| Lambda-matched static | .032088 | .247271 | 90, 1 | .032077 | 163, 2.05e-31 |
| **Continuous living** | **.031966** | **.249174** | — | **.031965** | — |
| Shadow gradient | .031925 | .254496 | 123, 4.85e-7 | .031954 | 38, 1 |
| Direct channel | .031898 | .260990 | 125, 9.59e-8 | .031930 | 28, 1 |
| Restarted living | .031966 | .263366 | 130, 1.07e-9 | .031967 | 130, 1.07e-9 |
| Static uniform | .038247 | .264045 | 131, 4.01e-10 | .038395 | 179, 1.18e-52 |
| Shuffled calibration | .760350 | .826091 | 169, 8.22e-38 | .995986 | 180, 6.53e-55 |

Each switched-phase comparison has 180 non-tied components. The reported values of `p = 1` correctly implement the amendment's positive-mean requirement. For example, the phase 2 previous-frozen comparison has an unmodified one-sided binomial tail of `0.941361`, followed by the mandatory assignment of `1.0` because the observed mean reduction is negative.

Continuous living ranks fifth in phase 2 and fourth in phase 3. It clears all four mandatory CPU comparisons in phase 3 and fails two in phase 2.

#### Integrated transient regret

I reconstructed per-component time-averaged squared errors using the eight locked checkpoints and trapezoidal integration over `[0,128]`.

| Phase and comparator | Mean reduction | Wins | Adjudicated p | Reported 95% CI | Independent 1M-draw 95% CI |
|---|---:|---:|---:|---|---|
| A₁ vs frozen | +.006201 | 179 | 1.18e-52 | [.005568, .006845] | [.005564, .006856] |
| C vs restart | +.017047 | 129 | 2.77e-9 | [.002067, .032447] | [.002190, .032346] |
| C vs frozen | −.002457 | 79 | 1 | [−.005953, .000926] | [−.005908, .000874] |
| A₂ vs restart | +.000058 | 179 | 1.18e-52 | [.000051, .000064] | [.000051, .000064] |
| A₂ vs frozen | +.000307 | 179 | 1.18e-52 | [.000261, .000353] | [.000262, .000353] |

**All five integrated mean reductions, comparator means, win counts and p-values reproduce.** Independent percentile bootstrapping with one million draws and NumPy seed `26` supports every reported interval within ordinary resampling variability and printed precision.

**Reproduction qualification:** The locked analyzer (`experiments/molecular_3d_reconstructed/tare3d_analyze.py:702`) records transient win tests but omits the interval values and their bootstrap seed tags. The committed report also omits those tags. Consequently, I cannot certify exact six-decimal replay of the originally reported transient bootstrap draws. This is a non-blocking reproducibility omission for the confirmatory verdict.

#### T5b speech rescoring

All 30 speech endpoints and 27 paired contrasts reproduce.

| Arm | Qwen phase 2 | Qwen phase 3 | OLMo-2 phase 3 |
|---|---:|---:|---:|
| Continuous living | 94.44% | 99.44% | 99.44% |
| Previous frozen | 94.44% | 99.44% | 99.44% |
| Lambda-matched static | 94.44% | 99.44% | 99.44% |
| Static uniform | 93.89% | 99.44% | 99.44% |
| Shuffled calibration | 92.22% | 13.89% | 14.44% |
| Availability static | 94.44% | 99.44% | 99.44% |
| KTA static | 94.44% | 99.44% | 99.44% |
| Direct channel | 93.89% | 99.44% | 99.44% |
| Restarted living | 93.89% | 99.44% | 99.44% |
| Shadow gradient | 93.89% | 99.44% | 99.44% |

Mandatory speech comparison p-values independently reproduce:

| Comparator | Qwen phase 2 | Qwen phase 3 | OLMo-2 phase 3 |
|---|---:|---:|---:|
| Previous frozen | 1 | 1 | 1 |
| Lambda-matched static | 1 | 1 | 1 |
| Static uniform | .50 | 1 | 1 |
| Shuffled calibration | .0625 | 4.38e-47 | 8.76e-47 |

The compound T5 failure is mandatory under the locked decision rule.

#### Shuffled-calibration explanation

The phase 2 deterministic shuffle independently produced 67 positive and 53 negative pair multipliers, giving `sum(flips) = +14`.

| Measurement | Recomputed |
|---|---:|
| Residual sign imbalance | +11.67% |
| Living calibration RMS | .779510 |
| Shuffled calibration RMS | .115045 |
| Amplitude ratio | 6.7757× |
| Shuffled CPU MSE | .826091 |
| Shuffled CPU molecule sign accuracy | 92.78% |
| Shuffled speech both-correct | 92.22% |
| Phase 3 flip sum | 0 |
| Phase 3 shuffled RMS | .024177 |

The weak positive residual and its normalization are consistent with the observed speech recovery. Establishing the exclusive causal contribution of that imbalance would require an additional balanced-shuffle control. The existing run establishes the numerical phenomenon.

### 8. Final disposition

**Result integrity — PASS. Reporting accuracy — FAIL pending corrections.**

The central positive result, unavailable confirmatory gates, switching failure and exploratory evidence tier are all supported by the archived data. The reporting discrepancies do not alter the Holm-5 decision.

The audit remained read-only. No repository files were created, modified, deleted, staged or committed. No new GPU inference was performed.
