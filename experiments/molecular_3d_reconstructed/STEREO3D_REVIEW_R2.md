# M3D-22 (`stereo3d01`) — Pre-Run Independent Adversarial Audit (Round 2)

- **Reviewer:** Independent Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, strictly read-only, zero predictive evaluation)
- **Thread:** [Astra Pre-Run Independent Audit R2 for M3D-22 (stereo3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A214641a9-6a91-4351-8a02-c41792bfd971%3Adelegate-task%3Am3d22-astra-prerun-r2-001)
- **Audited Receipts (Preserved Verbatim in `results/molecular_3d_reconstructed/stereo3d01/r2_superseded_outcome_blind/`):**
  - `cohort_lock.json` SHA-256: `9be33234daae97d14b290086c5659b664aa0b24efad030b9a66b290169659d5e`
  - `cohort_bundle.npz` SHA-256: `98f02ed166595772a5d8bb95174cd8d29402c1eaa3d97c22eeb11dc5d7d09d61`
  - `exclusion_universe.json.gz` SHA-256: `24d1d47fc28dff5e154685568c328ca6b265c378252f3c30bafa1b49b7bba7d1`
- **Round 2 Verdict:** **`NO-GO`** (`1 P0` new data-leakage discovery in `shard_003.parquet`, `P1.1`/`P1.2`/`P1.3`/`P2` all **`PASS`**, `P1.4` **`PARTIAL`** — justifying final bounded Round 3 verification)

---

## Summary of Round 2 Findings

| Finding | R2 Result | Details |
|---|---|---|
| **P0.1 (Historical)** | **PASS** | Exact reproduction of `127,493` historical keys, `78,972` multiring scaffolds, `16,824` flat SMILES; **0** historical key or scaffold crossings across all 7 splits. |
| **P0.1 (Dev Shards — NEW)** | **FAIL — P0** | `shard_003.parquet` contains **995,822 null `inchi` values** out of `1,000,000` rows (all having valid `SMILES`). Because `_inchi_to_ik14_chunk` read only `inchi`, those rows escaped exclusion, causing **22 confirmed development-shard connectivity crossings** (`1 A_cal`, `1 A_test`, `5 B_test`, `6 A_anchor`, `8 C_anchor`, `1 C_test`). |
| **P1.1** | **PASS** | Both living and shadow trajectories certified over `T=128` on both resolutions (max simplex err `1.67e-15 <= 1e-12`); dual certification enforced in G6. |
| **P1.2** | **PASS** | Unified on-device scoring path and unscored `T-1` exclusion verified (`0.0` zero-dose, duplicate, and manual scoring residuals on synthetic BF16). |
| **P1.3** | **PASS** | 76 spectral features, matched normalization, finite-width truncation diagnostic, static rank enforcement, and equal-energy 5-channel direct comparator verified. |
| **P1.4** | **PARTIAL** | Null-`inchi` rows on untouched shards (e.g., shard `061` CID `53588177`) entered stopping counts before `MolToInchiKey` enrichment; secondary slice caps (`6000/4000/3500`) were undocumented. |
| **P2** | **PASS** | Conformer diversity, fold-isolated scaling, component-blocked permutations, revised ring wording (`[0,12,6,0]`), and suffix scoring verified (nonblocking note: add suffix margin to `_score_text_oracle`). |

## Required Corrective Actions (Implemented Before Final Round 3 Audit)
1. Preserve R2 receipts verbatim under `r2_superseded_outcome_blind/`.
2. Derive development-shard `ik14` keys from `SMILES` (`MolToInchiKey` + standardized parent) whenever `inchi` is null/invalid across all 4 dev shards (`001..003, 043`), logging exact `n_from_inchi`, `n_from_smiles_fallback`, and `n_unparseable_smiles` per dev shard.
3. Compute exact RDKit `ik14`, `std_ik14`, `flat_smi`, and `multiring` inside `_scan_smiles_chunk` and enforce full exclusion **before** adding to pools or evaluating stopping thresholds (`post_scan_excl == 0`).
4. Remove secondary `[:6000]`/`[:4000]`/`[:3500]` slice caps so only the single documented deterministic cap set applies, add `mean_suf_margin` to `_score_text_oracle`, and update `STEREO3D_AMENDMENT_V1.md` with R2 addendum details before regenerating the final cohort.
