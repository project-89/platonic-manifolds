# M3D-23 (`ring3d01`) — Independent Pre-Run Audit Log (Round 1)

- **Auditor:** Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only, outcome-blind)
- **Thread:** [Astra Pre-Run Independent Audit R1 of M3D-23 (ring3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A7fd1402b-5381-48fe-8d28-f2d83161def0%3Adelegate-task%3Am3d23-astra-prerun-audit-r1)
- **Audited Baseline:** Commit 1 `d3c01013fc4bf83d13dae0d6b4794144f437acdb` + pre-Commit-2 code & R1 rejected cohort lock (`194f8185d83dec2ac7bd0c9865d8c357b258045bd02858ca249cb09a48b0c74b`, archived in `results/molecular_3d_reconstructed/ring3d01/r1_rejected_pre_audit/`)
- **Verdict:** **`FIX BEFORE COMMIT 2`** (`2 P0`, `1 P1`, `2 P2`)

## Checks Independently Verified PASS in R1
- **Lean 4 proofs (`lean/NormalBundleTransport.lean`):** `PROVEN (Lean 4)` — `15/15` compiled with `-DwarningAsError=true`, `0 sorry`, standard axioms only.
- **Physics (`ring3d_physics.py`):** Resolvent matches `p=2, tau=0.02`; translation pair-invariance matched synthetic coordinates within `3.77e-15`.
- **Inclusion & symmetry:** `110/250` low-amplitude pairs retained (zero Cremer–Pople rejection); all permitted symmetry checks exactly `0.0`; `21/21` historical & `27/27` split seals matched; `36/36` new cross-split ECFP4 checks `< 0.40` (max `0.396552`).
- **GPU intervention (`ring3d_gpu.py`):** Both cached tokenizers verified equal lengths, zero drift, zero atlas overlap; causal indexing & prefix cutoff passed; chiral OLMo-2 failure properly disclosed.
- **Inference (`ring3d_analyze.py`):** Holm-6, Bernoulli-KL bounds, `9,999`-replicate component bootstrap & permutation procedures, `G6` living CLR and shadow comparisons verified; synthetic replay matched byte-for-byte in `-B` and `-B -O`.
- **Tests (`test_ring3d.py`):** `6/6` passed under `-B` and `-B -O`; zero workstation-path leaks.

## Findings & Exact Dispositions (`M3D-23-AMEND-V1`)
1. **`P0-1` (Historical `ECFP4 >= 0.40` leak against M3D-22 retained archive: `1,295/2,759` records):**
   - *Fix:* Enforced stereo-blind `ECFP4 < 0.40` pre-stopping AND in final split validation against all `21,524` structured prior-study molecules (`4,700` M3D-22 retained + `16,824` M2D/M3D-01..21); extended untouched shard queue cleanly (`shard_094..124` pinned in `ring3d_amendment_sources.json`); preserved rejected R1 lock in `r1_rejected_pre_audit/`.
2. **`P0-2` (Development-shard multiring Murcko scaffold exclusion missing; witnesses `B_test_single[17]` vs shard 001 row 6733 and `B_test_single[155]` vs shard 002 row 1162):**
   - *Fix:* Unconditionally extract all `NumRings >= 2` Murcko scaffolds across all `4,000,000` rows of `shard_001..003, 043`, include in `excl["multiring"]` pre-stopping and in final validation, and cache verified bundle in `dev_shards_excl_v2.json.gz`.
3. **`P1-1` (Unconditional raw-SMILES extraction bypassed on `2,537,556` dev-shard rows):**
   - *Fix:* Removed conditional guards so every parseable SMILES across all `4,000,000` rows of `shard_001..003, 043` extracts `raw_ik14` (and `multiring_murcko` when `NumRings >= 2`) unconditionally (`n_smi_bypassed == 0`).
4. **`P2-1` (`G4` `ring_v2_stem_2` `complete=false` disclosure):** Preserved exact distinction (`8/8` antisymmetric contrast vs `7/8` OLMo-2 / `3/8` Qwen strict neutral-centered bilateral) in `RING3D_AMENDMENT_V1.md` and final results.
5. **`P2-2` (`G5` chart bar in `ring3d_view.py`):** Relabeled confirmatory `G5 Mol C` bar (`C_test_ind` molecular accuracy) and separated secondary chiral LLM steering bars as `Diag Q C` / `Diag O C`.
