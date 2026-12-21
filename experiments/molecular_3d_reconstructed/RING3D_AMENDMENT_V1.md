# M3D-23 (`ring3d01`) — Outcome-Blind Pre-Run Amendment V1 (`M3D-23-AMEND-V1`)

- **Parent Commit 1:** `d3c01013fc4bf83d13dae0d6b4794144f437acdb` (preserved unchanged)
- **Trigger:** Independent Read-Only Outcome-Blind Pre-Run Audit R1 by Astra (`FIX BEFORE COMMIT 2`, `2 P0`, `1 P1`, `2 P2`; zero predictive evaluations or GPU steering runs performed)
- **Rejected R1 Lock Preserved Verbatim:** `results/molecular_3d_reconstructed/ring3d01/r1_rejected_pre_audit/cohort_lock.json` (`1872dce5a1d7d3e1663b199540a2179a311933cbe383cc38e287159916194fb6`) & `cohort_bundle.npz` (`194f8185d83dec2ac7bd0c9865d8c357b258045bd02858ca249cb09a48b0c74b`; note `ring3d_amendment_sources.json` field `r1_rejected_lock_sha256` records the rejected bundle's SHA-256 while both rejected files are preserved verbatim on disk)
- **Amendment Sources Pin:** `experiments/molecular_3d_reconstructed/ring3d_amendment_sources.json`

---

## 1. Exact Outcome-Blind Corrections Applied Before Commit 2

1. **Resolves `P0-1` (Historical & M3D-22 `ECFP4 < 0.40` Disjointness):**
   - Enforce stereo-blind `ECFP4 < 0.40` (Morgan radius 2, 2048 bits, `includeChirality=False`) BOTH **pre-stopping during shard mining** AND **exhaustively in final split validation** against all **`21,524` tracked prior-study molecules with retained SMILES**: all `4,700` M3D-22 retained molecules (`m3d22_retained_4700.json.gz`, `21/21` seals verified) PLUS all `16,824` tracked historical `M2D-L16` and `M3D-01..M3D-21` molecules (`stereo3d01/exclusion_universe.json.gz`). (Historical `M2D-L1..L9` archives store connectivity `ik14` keys (`125,652`) and Murcko scaffolds (`78,068`) rather than SMILES, all of which remain enforced in `excl["ik14"]` and `excl["multiring"]`.)
   - Exact per-split `max_historical_ecfp4` (`< 0.40` for all 9 splits) is logged in `cohort_lock.json`.
   - Scope clarification for Hard Invalidation #1: `ECFP4 < 0.40` applies pairwise across all `9` M3D-23 splits AND against all `21,524` tracked prior-study molecules with retained SMILES (`M2D-L16` + `M3D-01..M3D-22`); against the `4,000,000` unscreened PubChem feasibility rows in `shard_001..003, 043`, exclusion enforces unconditional exact `ik14` (InChI + raw SMILES), `std_ik14`, and nonempty multiring (`>= 2` rings) Murcko scaffold disjointness (since 4M general PubChem rows densely cover small-molecule ECFP4 space at 0.40).
2. **Resolves `P0-2` (Development-Shard Multiring Murcko Scaffold Exclusion):**
   - Extract nonempty multiring (`NumRings >= 2`) Murcko scaffolds unconditionally from EVERY parseable SMILES row across all `4,000,000` rows of `shard_001.parquet`, `shard_002.parquet`, `shard_003.parquet`, and `shard_043.parquet`, adding all of them to `excl["multiring"]` both pre-stopping and in final validation.
3. **Resolves `P1-1` (Unconditional Raw-SMILES Connectivity Extraction on Development Shards):**
   - Extract `Chem.MolToInchiKey(strip_stereo(MolFromSmiles(smi)))[:14]` unconditionally on **every** parseable SMILES row across all `4,000,000` development-shard rows (`n_smi_bypassed == 0`), in addition to `InchiToInchiKey` and standardized-parent extraction. Archive the verified development-shard exclusion artifact (`dev_shards_excl_v2.json.gz`) with exact SHA-256 and per-shard audit counts in `cohort_lock.json`.
4. **Deterministic Untouched Shard Extension (`shard_094.parquet .. shard_124.parquet`):**
   - Because enforcing strict `ECFP4 < 0.40` against M3D-22's `2,900` alkenes admits `~20%` of new alkene pairs, `ring3d_amendment_sources.json` pins the remaining `31` completely untouched PubChem-124M shards (`shard_094..shard_124`, exact LFS SHA-256 digests at revision `d4240af10be3a99139ae33e240afcd1807dcb52d`), scanned sequentially after `shard_069..093` strictly until all `ECFP4`-filtered and dev-scaffold-filtered pools reach their deterministic pre-stopping thresholds or all `56` untouched shards are exhausted.
   - **Actual Execution Disclosure (`P2-3`):** The deterministic scan exhausted all `56` untouched PubChem-124M shards (`shard_069..124`, `55,431,215` rows), yielding `450` eligible `ECFP4`-novel Cohort A pairs (below the early-stop margin of `580`, while fully satisfying the preregistered `160` calibration + `240` test pairs alongside full targets on all remaining 7 splits).
5. **Resolves `P2-1` & `P2-2` (Non-Blocking Reporting Clarity):**
   - Preserve exact disclosure that `ring_v2_stem_2` recorded `complete=false` under strict neutral-centered bilateral screening (`7/8` OLMo-2, `3/8` Qwen; `8/8` strong antisymmetric `trans - cis` contrast in both models).
   - Relabel the `ring3d_view.py` chart bar for Gate `G5` to show confirmatory `C_test_ind` molecular accuracy (`G5 Mol C`), keeping secondary chiral LLM steering strictly labeled as diagnostic (`Diag Q C`, `Diag O C`).
