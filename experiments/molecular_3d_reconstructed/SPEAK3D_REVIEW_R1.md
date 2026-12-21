# M3D-25 (`speak3d01`) — Independent Pre-Run Adversarial Audit (Round 1)

- **Reviewer:** `gpt-6.3-astra` (`reasoningEffort: xhigh`, read-only independent delegate)
- **Audit Thread:** `[Astra Pre-Run Independent Audit R1 for M3D-25 (speak3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A3dc15bad-625f-46fc-b8e4-57dfa6a0d455%3Adelegate-task%3Am3d25-astra-prerun-audit-r1-001)`
- **Parent Commit Audited:** `e78dd66edff09ff9919e3c7219cd3552231e6c25` (Commit 1b) + uncommitted Commit 2 candidate files & R1 cohort/doses (now preserved in `results/molecular_3d_reconstructed/speak3d01/r1_rejected_pre_audit/`)
- **Verdict:** **REVISE BEFORE COMMIT 2** (`2 P0`, `5 P1`, `5 P2`)
- **Path Normalization Note:** Workstation-local absolute prefixes from the raw delegate response have been normalized to repository-relative paths below; all scientific text, tables, numbers, and SHA-256 receipts are preserved verbatim.

---

The study asks whether molecular geometry can steer a language model to describe spatial relationships correctly. The underlying mathematics and much of the scoring machinery held up, but the proposed experiment is not ready. Earlier molecules slipped through the exclusion process, and some molecules were assigned the wrong handedness. Both problems can be corrected before committing GPU resources, while preserving the original screen and all existing receipts.

## Technical Details & Receipts

**R1 verdict — REVISE BEFORE COMMIT 2**

**Evidence tier — PRELIMINARY / EXPLORATORY.** Two confirmed scientific blockers warrant rebuilding the cohort before execution.

### P0 — Blockers

#### 1. Historical exclusion fails on actual retained molecules

The exclusion builder (`experiments/molecular_3d_reconstructed/speak3d_cohort.py:134`) searches the L18/L19B locks for four nonexistent key lists. It consequently adds **zero molecules** from those studies to the fingerprint reference.

I independently loaded both SHA-verified archives, L18 (`broader_cohort.json`, SHA-256 `8759cdc0025171d201926de281c4bf8844b72e7dce76f9bbfd7a6b6ebd92282e`) and L19B (`l19_broader_fresh_cohort.json`, SHA-256 `1fd1d9ced184cdd675d77f1f15db1b5f13b47e1233188505aa25b9b452ccd516`), and recomputed stereo-blind Morgan radius-2, 2048-bit Tanimoto similarities.

| Sealed split | Distinct pairs violating ECFP4 < 0.40 |
|---|---:|
| A_cal | 1 |
| B_test | 8 |
| C_cal | 7 |
| C_test | 11 |
| **Total** | **27** |

The worst observed overlap is **0.616667** between `QMHHIAZTUKRYAG` and L18 anchor `CIZXTJMGFMLFND`.

The existing 27,914-reference comparison genuinely passes, with maximum similarity 0.397260. The reference universe is incomplete.

**Required fix:** Load the actual 6,300 L18 and 1,800 L19B molecular records, verify their pinned hashes, derive all exclusion representations, and rebuild every split deterministically. Preserve the superseded cohort and dose receipts.

#### 2. Incorrect handedness and an ineligible chiral pair

The inherited classifier (`experiments/molecular_3d_reconstructed/ring3d_cohort.py:756`) and conformer validator (`experiments/molecular_3d_reconstructed/ring3d_cohort.py:1206`) use legacy `FindMolChiralCenters`.

Accurate `rdCIPLabeler` reverses both partner labels for these zero-based indices in the sealed R1 cohort (`results/molecular_3d_reconstructed/speak3d01/r1_rejected_pre_audit/cohort_lock.json:1569`).

| Split | Index | InChIKey-14 |
|---|---:|---|
| C_cal | 69 | `GQNIYMJRDYPFBG` |
| C_cal | 79 | `ZTNUEKLONYJHFR` |
| C_test | 8 | `CVCOXTPZTMGAOW` |
| C_test | 84 | `FMHLUVLEYQIBHA` |

I reproduced the reversals from all four regenerated conformers of both partners. RDKit 2025.09.1 and 2026.09.3 agree.

Additionally, `C_test[20]`, `XODQDHCSIWMHFA`, has two unspecified stereogenic sites beyond the designated center. Coordinate replay confirmed additional stereochemistry varying across conformers.

**Required fix:** Use the accurate CIP assignment already established in M3D-24, reject additional potential stereochemistry, and require a genuine four-coordinate target compatible with the Clifford extractor and four-ligand prompts. Apply the same criterion during coordinate revalidation.

### P1 — Substantive fixes

1. **Undocumented calibration reduction.** Protocol §2 (`experiments/molecular_3d_reconstructed/SPEAK3D_PROTOCOL.md:38`) specifies 180 alkene pairs and at least 150 components. The candidate ladder (`experiments/molecular_3d_reconstructed/speak3d_cohort.py:64`) silently permits 60, which is the realized sample. Record an explicit outcome-blind shortfall amendment before rebuilding. The existing shard amendment does not authorize this reduction.

2. **Cache parity fails open.** Active preflight (`experiments/molecular_3d_reconstructed/speak3d_gpu.py:562`) counts cached-versus-uncached mismatches over only six rows, then ignores that count in the failure condition. Check all 60 rows and abort on any discrepancy. Add equivalent constant-direction parity and active FC-tail versus full-forward parity.

3. **Incomplete secondary comparison ladder.** Dose export (`experiments/molecular_3d_reconstructed/speak3d_physics.py:731`) and GPU arm lists (`experiments/molecular_3d_reconstructed/speak3d_gpu.py:95`) carry only `living_clr` and `static_uniform` through the downstream language evaluation. Six additional fitted comparator arms stop at molecular scoring. Restore the promised end-to-end comparisons or explicitly amend their scope. Also distinguish calibration-optimal regularization from actual live-matched shrinkage.

4. **Reassignment inference requires justification.** The sign-flip implementation (`experiments/molecular_3d_reconstructed/speak3d_physics.py:646`) matches the written algorithm, but independent sign flips of `live − mean(reassign_0..3)` lack guaranteed joint exchangeability. Reassignments share molecular doses across components, and a single binary score minus the average of four binary scores need not be symmetric under equal expected performance. Predeclare a correspondence randomization test that respects the actual assignment structure, or qualify the inference as assumption-dependent.

5. **Chiral readout specification differs from execution.** Protocol §3 (`experiments/molecular_3d_reconstructed/SPEAK3D_PROTOCOL.md:58`) specifies `tau = 3.0`. The actual extractor (`experiments/molecular_3d_reconstructed/stereo3d_physics.py:286`) uses six spectral shifts, producing 18 features followed by uncentered ridge calibration. Document the actual locked computation.

### P2 — Non-blocking corrections

- The amended OLMo chiral screen passes **0/6**, not 1/6. The closest slot has `c_neg_fdiv = −0.234375`, missing the required −0.25. Eligibility remains unchanged.
- The shard amendment should acknowledge earlier L7–L9 planar scans of shards 004–006, 010, 012–017 and 019. The central single-site 3D provenance correction remains supported.
- The parser (`experiments/molecular_3d_reconstructed/speak3d_parser.py:323`) misclassifies spaced `counter clockwise` as positive and misses explicit subsequent negations. Archived screen selections reproduce unchanged. Preserve the locked primary parser if adding sensitivity diagnostics.
- G4/G5 mirror failures (`experiments/molecular_3d_reconstructed/speak3d_analyze.py:402`) correctly force the final gate probability to 1.0, but the nested `p_raw` remains inconsistent. Bootstrap intervals are also missing across several promised comparator arms.
- Dose export computes held-out molecular metrics internally before discarding them. The sealed JSON contains no held-out performance metrics, and I found no feedback into fitting. Separate export from outcome evaluation for cleaner custody.

### Checks that passed

| Audit area | Independent result |
|---|---|
| Commit custody | `3a6e908` and `e78dd66` verified. Screen, source and Lean pins match. |
| Screen selections | Both ring-open selections, OLMo ring-direct, bilateral ring FC 8/8, Qwen chiral FC 4/6 and chiral-open reproduced. G6 remains unavailable. |
| Cohort geometry | 540 distinct retained pairs. Internal maximum ECFP4 0.393939. A_cal has zero nonaromatic rings. B_test has exactly 36 pairs per cell and six per cell per tile. |
| Mirror controls | Exact zero even-feature, blind-dose and odd-dose residuals. |
| Dose reconstruction | All 28 arrays reproduced exactly without test-label inputs, including swaps and distinct marginal-preserving reassignments. |
| Paired PRESS | Explicit deleted-pair refits agree within `2.22e−16`. Independent finite-difference gradient error `6.80e−11`. |
| GPU implementation | Tiny CPU BF16 Qwen2 and OLMo2 smoke checks passed. FC full-forward margin difference zero, cache mismatches zero, maximum constant-direction norm error `4.77e−7`. |
| Analyzer | KL bounds, intersection-union maxima, Holm-6 and G6 preservation match the protocol. In-memory synthetic `-B -O --verify` replay passed. |
| Lean | All nine named theorems (`experiments/molecular_3d_reconstructed/lean/Speak3DClosure.lean:416`) compile with warnings treated as errors, zero proof holes and only standard axioms. Cache equivalence remains conditional on its stated refinement premises. |
| Unit tests | 18/18 passed. |

**Receipts**

- Screen SHA-256 `b5796d8ccf6e3d75c1bf4a2ba6571520b093e621886c4c6931f99625d802103a`
- R1 Cohort bundle SHA-256 `0243efc44d9750381971acbec6015d82d8733f07e7f2bac790ae027f38f20ad2` (superseded, preserved in `r1_rejected_pre_audit/`)
- R1 Dose bundle SHA-256 `e81a2d49419ae628d242a22e3c2a80570ee54ecc74f38d9e086a2e57377b0710` (superseded, preserved in `r1_rejected_pre_audit/`)

All 39 evaluation-shard and four development-shard file hashes matched. Development exclusions were checked through pinned historical digests, scaffold intersections and targeted connectivity lookups. I did not complete a separate full reconstruction of all development keys.

No files or Git state were changed. No GPU experiment or held-out performance evaluation was run. Real CUDA BF16 parity and real-receipt replay remain unverified.

**Recommendation:** Preserve this candidate as the superseded R1 cohort, correct the scientific blockers, rebuild outcome-blindly, and restrict R2 to verification of these fixes before authorizing Commit 2.
