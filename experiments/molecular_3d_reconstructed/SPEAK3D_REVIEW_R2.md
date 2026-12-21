# M3D-25 (`speak3d01`) — Independent Pre-Run Adversarial Audit (Round 2 — Final)

- **Reviewer:** `gpt-6.3-astra` (`reasoningEffort: xhigh`, read-only independent delegate)
- **Audit Thread:** `[Astra Pre-Run Independent Audit R2 for M3D-25 (speak3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ac21450c5-0cb4-45c5-bf6a-25f2dde5bddd%3Adelegate-task%3Am3d25-astra-prerun-audit-r2-001)`
- **Parent Commit Audited:** `e78dd66edff09ff9919e3c7219cd3552231e6c25` (Commit 1b) + R2 candidate code, amendment, cohort, and doses
- **Verdict:** **APPROVE FOR COMMIT 2** (`0 P0 · 0 P1`)
- **Path Normalization Note:** Workstation-local absolute prefixes from the raw delegate response have been normalized to repository-relative paths below; all scientific text, tables, numbers, and SHA-256 receipts are preserved verbatim.

---

The rebuilt study is ready to proceed. The earlier problems with overlapping molecules and incorrect handedness have been resolved, and the independent replay reproduced the sealed molecular inputs exactly. The revised execution checks also correctly stop when a discrepancy is introduced. The remaining issues concern documentation and receipt handling, and none changes the scientific outcome or requires another review round.

## Technical Details & Receipts

**Verdict — APPROVE FOR COMMIT 2**

**Evidence tier — PRELIMINARY / EXPLORATORY**

**R2 disposition — 0 P0 · 0 P1 · non-blocking P2 notes below.**

Audited parent `e78dd66edff09ff9919e3c7219cd3552231e6c25` plus the uncommitted R2 candidate.

### P0 verification

**P0-1 — RESOLVED.** Independently reconstructed the historical fingerprint universe and compared every sealed pair using stereo-blind Morgan radius 2, 2048-bit fingerprints.

| Reference | Comparisons | Maximum Tanimoto | Violations ≥ 0.40 |
|---|---:|---:|---:|
| Prior 27,914 | 15,073,560 | 0.397260 | 0 |
| Raw L18 | 3,402,000 | 0.397059 | 0 |
| Raw L19B | 972,000 | 0.397059 | 0 |
| Internal pairwise | 145,530 | 0.393939 | 0 |

Both external archive hashes match their tracked locks. Independently reconstructed all 8,100 flat SMILES, 8,100 connectivity keys and 6,300 multiring scaffolds with **zero missing or extra entries** in the compressed exclusion archive. One historical duplicate explains the final 36,013-reference count.

**P0-2 — RESOLVED.** Extended the requested coordinate spot-check to a complete replay using RDKit 2026.09.3.

| Verification | Result |
|---|---:|
| Cohort C exact input CIP | 600/600 |
| Additional potential stereogenic sites | 0 |
| Three-coordinate targets | 0 |
| Incorrect handedness | 0 |
| Independently embedded conformers revalidated | 2,400/2,400 |
| Exact reflected conformers revalidated | 720/720 |
| Regenerated feature discrepancies | 0 |
| Cohort A exact E/Z agreement | 120/120 |

All 540 connectivity keys are distinct. No repeated multiring scaffold was found. Cohort B independently reclassified correctly across all five cells and six balanced tiles.

### P1 verification

| Finding | Disposition | Independent verification |
|---|---|---|
| P1-1 | Resolved | Amendment authorizes both supply ladders. Realized splits are 60/180/120/180. |
| P1-2 | Resolved | Tiny CPU BF16 Qwen2 and OLMo2 passed ring and chiral preflights. Dynamic and constant cache mismatches both zero. FC maximum difference 0.0. |
| P1-3 | Resolved | All nine ladder arms reach primary FC evaluation and six reach primary free generation. Live-matched regularization exactly equals realized live regularization in both domains. |
| P1-4 | Resolved | Assumption-dependent inference explicitly disclosed. Per-replicate diagnostics and maxima verified using synthetic inputs. |
| P1-5 | Resolved | Six spectral shifts, 18-dimensional extractor and uncentered ridge with λ = 0.05 agree with execution. |

The CPU preflight additionally rejected intentionally injected last-row discrepancies independently in dynamic generation, constant generation and FC scoring. Maximum observed constant-direction norm error was `2.98e-8`.

**All 42 dose arrays reproduced bit-exactly with both held-out label arrays omitted.** Mirror symmetry residuals were exactly zero. All 20 unit tests passed.

### P2 verification and residual notes

- **Screen correction verified.** OLMo chiral FC qualifies 0/6 at the locked alpha. Qwen qualifies 4/6.
- **Shard disclosure verified.** Earlier planar scans are acknowledged and supported by historical panel locks.
- **Parser mitigation verified.** The primary parser remains unchanged from Commit 1a. Both sensitivity flags fired on targeted synthetic examples. The original parsing limitations remain intentionally preserved.
- **Analyzer correction verified.** Synthetic mirror failures propagated `p_raw = 1.0` consistently through nested and Holm summaries. Arm-level bootstrap intervals and the declared living-versus-static contrast intervals are present.
- **Outcome-blind computation verified, with a custody qualification.** `experiments/molecular_3d_reconstructed/speak3d_analyze.py:50` still materializes the whole NPZ through `dict(np.load(...))`, including test-label arrays. A synthetic mapping confirmed this. The fitting code never consumes those labels in export mode, and exact label-free replay establishes that they do not affect doses. Exclude those keys during loading to make the literal “never reads” statement accurate.

Additional non-blocking documentation and custody observations:

- The amendment should distinguish the 36,013-molecule fingerprint reference from development-shard connectivity and scaffold exclusions. The development archive records 4,275,222 base development keys and 4,292,903 combined baseline keys.
- The preserved R1 review retains the scientific findings and receipts, with minor formatting and explanatory additions beyond path normalization.
- Repository `.gitignore` excludes all four R1/R2 NPZ bundles. Include them explicitly when sealing Commit 2.

### Verified SHA-256 receipts

| Artifact | SHA-256 |
|---|---|
| `results/molecular_3d_reconstructed/speak3d01/m2d_l18_l19b_excl.json.gz` | `674efe504e9699bc067e65fd0b533b70b66ebfd624a7821672a3b8ca9b3182aa` |
| `results/molecular_3d_reconstructed/speak3d01/cohort_bundle.npz` | `1b4e500c14911adcfdaae68d2c58eed7407e4974e6b4ec0ae4f2491f98d4f4e3` |
| `results/molecular_3d_reconstructed/speak3d01/cohort_lock.json` | `b42c4a39a6ed88dc67c92fc727f2a0c87e7ad4237d0cf34cb572e375e2e6b026` |
| `results/molecular_3d_reconstructed/speak3d01/doses_bundle.npz` | `2ae539a8ec3c04127e5c66efa703bda24a0495737174bffb93d5ed0f54242c86` |
| `results/molecular_3d_reconstructed/speak3d01/doses_lock.json` | `16bad6a659cbc8a1ce8a58dca49d466f6abbed1574a558a05364d560f50d3d47` |

Both superseded R1 bundle hashes match the original review, and both generations’ lock chains agree.

**Outcome blindness preserved.** No held-out molecular performance metrics were computed or reported. No GPU experiment was run. No repository files or Git state were changed. Full-scale CUDA parity remains an execution-time check.

**Final recommendation — APPROVE FOR COMMIT 2.** Close the bounded pre-run review here. No third round is warranted.
