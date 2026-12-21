# M3D-25 (`speak3d01`) — Independent Post-Run Verification Audit

- **Reviewer:** `gpt-6.3-astra` (`reasoningEffort: xhigh`, read-only independent delegate)
- **Audit Thread:** `[Astra Post-Run Independent Audit of M3D-25 (speak3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ae7661377-c860-451f-a4fa-cc0e1cd12904%3Adelegate-task%3Am3d25-astra-postrun-audit-001)`
- **Commit Audited:** `35f59d96c9c427edfa2226b0ac82e17bde6e7141` (Commit 2b) + completed NVIDIA L4 raw GPU artifacts, `summary.json`, and `receipts.sha256`
- **Verdict:** **PASS FOR COMMIT 3** (`0 P0 · 0 P1`)
- **Path Normalization Note:** Workstation-local absolute prefixes from the raw delegate response have been normalized to repository-relative paths below; all scientific text, tables, numbers, and SHA-256 receipts are preserved verbatim.

---

The study tested whether molecular geometry could steer language models toward correct descriptions of spatial relationships. The results are mixed but reproducible. Both models could use geometry to distinguish alternatives, while spontaneous explanations depended heavily on wording and signal strength. The adaptive molecular method performed well, although its advantage over static alternatives was narrower than originally reported. The next experiment should test whether signal strength and prompt sensitivity explain these differences on fresh molecules.

## Technical Details & Receipts

**Audit verdict — PASS FOR COMMIT 3**

**Disposition — 0 P0, 0 P1.** The numerical receipts and gate decisions are correct. The reporting corrections below should accompany Commit 3.

**Evidence tier — PRELIMINARY / EXPLORATORY** for all empirical outcomes. **PROVEN (Lean 4)** applies strictly to the formal statements under their stated premises.

### Independent recomputation

I independently rescored the raw transcripts and forced-choice arrays, recomputed the component-level tests, and applied Holm correction across all six slots.

| Gate | Independently verified result | Raw p | Holm p | Verdict |
|---|---|---:|---:|---|
| G1 | Qwen 0.2333, OLMo-2 0.6556 both correct | 1.0 | 1.0 | **FAIL** |
| G2 | OLMo-2 0.9889 both correct, 0.9944 accuracy | 0.0001 | 0.0006 | **PASS** |
| G3 | Qwen I/P 0.9993/1.0000, OLMo-2 1.0000/1.0000 | 0.0001 | 0.0006 | **PASS** |
| G4 | Qwen I/P 0.9023/0.9333, breadth 6/6 | 0.0001 | 0.0006 | **PASS** |
| G5 | Qwen 0.8056 both correct, 0.8806 accuracy | 0.0001 | 0.0006 | **PASS** |
| G6 | Screen-ineligible, preserved in family | 1.0 | 1.0 | **UNAVAILABLE** |

All **181 arm scores, 56 primary statistical checks, 56 replicate reassignment contrasts and 45 living-versus-static confidence intervals** matched the archived analysis.

The reassignment tests retain the amendment’s stated exchangeability and symmetry qualifications.

### Negative findings and controls

- **G1:** OLMo-2 individually passed at `p = 0.000142328`. Qwen achieved 0.6167 accuracy and failed all absolute thresholds despite beating the required null controls at `p = 0.0001`.
- **Ring mechanism:** The five reported mean cis doses reproduce. Qwen correctly classified 41/75 cis examples stronger than −0.97, versus 1/105 weaker examples. This supports a post-hoc transition region, without establishing a deterministic threshold or proving chair puckering caused the attenuation. Sign-only reached 1.0000 and local-plane reached 0.9278 on both recipients.
- **G4/G5:** Exact-mirror E(3) score residual was zero. Both blind controls produced identical mirror transcripts and token sequences across all 180 pairs. G5 achieved complete parsing, zero conflicts and zero sensitivity flags.
- **G6:** Confirmed 0.797685 joint positive alignment, 0.0000 strict raw reversal, and signed centered margins of +0.025131 away and +0.024562 toward. The recorded `same_sign_rate` specifically measures joint correct-sign alignment.
- **Unscreened transfer:** Qwen ring-open scored 0.0500. OLMo-2 ring-open, OLMo-2 ring-direct and Qwen chiral-open each scored 0.0000.

### Dynamic versus constant steering

| Endpoint | Dynamic − constant | Bootstrap 95% CI |
|---|---:|---:|
| Qwen G1 | +23.33 pp | +17.22 to +30.00 |
| OLMo-2 G1 | **−31.11 pp** | −37.78 to −24.44 |
| OLMo-2 G2 | 0.00 pp | 0.00 to 0.00 |
| Qwen G4 individual accuracy | +2.87 pp | +1.71 to +3.98 |
| Qwen G5 | +75.00 pp | +68.33 to +81.11 |

OLMo-2 ring-open constant steering achieved **0.9667 versus dynamic 0.6556**. This dissociation must remain prominent.

### Reporting corrections

**The claim that living CLR achieved the lowest molecular MSE in both domains is incorrect.** Independent reconstruction from the calibration states reproduced the following ranking.

| Molecular readout | Ring MSE | Chiral MSE |
|---|---:|---:|
| Direct single-channel | **0.02856860** | 0.25380584 |
| Shadow initial gradient | 0.02857744 | 0.23578090 |
| KTA static | 0.02861862 | 0.23549399 |
| Living CLR | 0.02863547 | **0.23181053** |

Living CLR ranked fourth on rings and first on chirality. Four-decimal rounding concealed the ring ordering.

The Qwen chiral-open advantage over `static_loocv_uniform` reproduced at **+7.22 pp [0.56, 13.89]**. Avoid describing that comparator as over-shrunk. Its effective regularization was 0.01995 versus living CLR’s 0.83995, and its mean absolute normalized dose was larger.

The other 44 living-versus-control intervals included zero. Report this as no detected downstream advantage, without claiming formal statistical equivalence.

### Custody and execution verification

- Verified the exact consecutive commit chain `3a6e908 → e78dd66 → c9d5240 → 35f59d9`.
- Verified the preserved R1 and accepted R2 bundle-lock chains, amended shard manifest, exclusion archive, 540 independent structural pairs, exact input CIP classifications and maximum internal ECFP4 similarity of 0.393939.
- All **42 dose arrays** reproduced bit-exactly with held-out label arrays omitted.
- Commit 2b changed only the amendment and GPU preflight instrumentation. The generation helper gained optional diagnostics. Molecules, doses, prompts, parsers, scoring decisions and production decoding remained unchanged.
- The recorded execution history confirms the initial preflight abort, the exact `27.375 == 27.375` Qwen tie, and the corrected routing-slice diagnostic before molecular scoring.

**Preflight qualification:** All four model/domain combinations passed the amended tolerance checks. FC tail residuals, pre-cut spreads, zero-alpha errors, pre-assistant errors and header weights were exactly zero. Qwen nevertheless recorded raw cached-versus-uncached mismatches of 10/60 dynamic and 10/60 constant on rings, and 10/60 dynamic and 20/60 constant on chirality. All were within the amended rule. OLMo-2 recorded zero raw mismatches. Do not claim unconditional bit-exact GPU cache parity.

### Replay and SHA-256 receipts

- **11/11 SHA-256 checks passed.**
- **Byte-exact `-B -O --verify` replay passed.**
- **9/9 named Lean theorems passed** with warnings treated as errors and only the allowed standard axioms.
- GPU execution was audited through its archived raw outputs and execution records. No new GPU evaluation was performed.

| Artifact | Verified SHA-256 |
|---|---|
| `results/molecular_3d_reconstructed/speak3d01/receipts.sha256` | `79dc49c3c6e13cd8c26f33f0083bba13abcf1ccc79e353762aa9c4e5212867e0` |
| `results/molecular_3d_reconstructed/speak3d01/raw/gpu_meta.json` | `f1d42066e09eeb90822df20ae8bb4315826b4c9d16051dcefd58e9953dbef713` |
| `results/molecular_3d_reconstructed/speak3d01/summary.json` | `83d6f8fc7593dfdc65513cc64a687b2691744b6399aadb655128d4bffa8e8e50` |
| `experiments/molecular_3d_reconstructed/lean/Speak3DClosure.lean` | `a3674ce9d5e4e0b60c42513d745bbb56566f9ecf2a516639e9c166429895f168` |

**Commit custody note:** Both raw GPU NPZ files are ignored by `.gitignore` and require explicit inclusion when sealing Commit 3.

No repository files or Git state were modified during this audit.

**Final verdict — PASS FOR COMMIT 3.** Preserve the numerical receipts unchanged, incorporate the reporting corrections, and close the bounded review.
