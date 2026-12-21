# M3D-23 (`ring3d01`) — Independent Pre-Run Audit Record (Round 2 Verification)

- **Audit Round:** Round 2 of 2 (Bounded Verification Round — Closes Pre-Run Scientific Review)
- **Reviewer:** Independent read-only cold-start audit by Codex / `gpt-6.3-astra` (`reasoningEffort=xhigh`)
- **Audit Thread:** `[Astra Pre-Run Independent Audit R2 of M3D-23 (AMEND-V1)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Afaf0d1cf-7dca-4828-89f9-e8bf6848866a%3Adelegate-task%3Am3d23-astra-prerun-audit-r2)`
- **Parent Commit 1 Verified:** `d3c01013fc4bf83d13dae0d6b4794144f437acdb`
- **Epistemic Status at Audit Time:** `HYPOTHESIS` (strictly outcome-blind; zero predictive evaluations and zero GPU steering executed)
- **Verdict:** **`READY FOR COMMIT 2 & LOCKED GPU RUN`** (`0 P0 / 0 P1 / 3 P2`)

---

## 1. Plain-English Summary

Astra independently re-verified every single Round 1 exclusion and reporting fix from scratch across all 85 cached PubChem shards, 4,000,000 development-shard rows, 59.3 million historical fingerprint comparisons, and 3.0 million cross-split comparisons. All three blocking Round 1 defects (`P0-1`, `P0-2`, `P1-1`) and both Round 1 reporting notes (`P2-1`, `P2-2`) passed cleanly with zero violations. Three minor non-blocking reporting/archival clarifications (`P2-1`, `P2-2`, `P2-3`) were logged and documented without altering any selected molecule, physics routine, or statistical estimator. Pre-run scientific review is closed; the amended cohort is ready for Commit 2 and the locked dual-7B GPU run.

---

## 2. Independent Verification Summary

| Check | Independent Result | Status |
|---|---|---|
| `P0-1` Historical `ECFP4 < 0.40` (vs `21,524` tracked prior-study SMILES) | `59,320,144` comparisons, `0` violations (global max `0.397436`; all `9/9` per-split maxima matched) | PASS |
| `P0-1` Cross-split `ECFP4 < 0.40` (`36` split pairs) | `3,020,484` comparisons, `0` violations (max `0.396825`; all `36/36` matched) | PASS |
| `P0-2` Development-shard multiring Murcko scaffolds | `1,480,782` unique archived scaffolds (`8,198`-row raw Parquet spot check including both R1 witnesses at shard 001 row 6733 & shard 002 row 1162), `0` collisions across all `995` selected multiring molecules | PASS |
| `P1-1` Unconditional raw-SMILES extraction (4M dev rows) | `0` bypassed rows across shards `001/002/003/043`; reconstructed M3D-22 baseline `4,292,903` (`4d2417ee...`) & final combined `4,297,768` (`3018104d...`) SHA-256 exact matches; `0` connectivity/parent collisions | PASS |
| Provenance & Seals | `85/85` cached shards SHA-verified; `23/23` Commit-1 inputs, `21/21` M3D-22 seals, `27/27` amended split seals, and `2,581` component IDs matched exactly | PASS |
| Bundle & Symmetry | `630` NPZ arrays, `20,234,966` finite values, `18/18` symmetry residuals exact `0.0` | PASS |
| Cremer–Pople-Free Inclusion | `114/250` low-projection pairs (`min\|f\| < 0.15`) & `11` parity-disagreement pairs retained | PASS |
| Tests & Path Hygiene | `7/7` tests passed under `-B` and `-B -O`; `0` workstation-path leaks across 24 files, decompressed archives, and 1,260 NPZ members | PASS |

---

## 3. Non-Blocking `P2` Notes Preserved Verbatim

1. **`P2-1` (Rejected R1 archive checksum attribution):** `ring3d_amendment_sources.json` field `r1_rejected_lock_sha256` records the rejected bundle's SHA-256 (`194f8185d83dec2ac7bd0c9865d8c357b258045bd02858ca249cb09a48b0c74b`), while the rejected JSON lock's own SHA-256 is `1872dce5a1d7d3e1663b199540a2179a311933cbe383cc38e287159916194fb6`. Both files are preserved verbatim under `results/molecular_3d_reconstructed/ring3d01/r1_rejected_pre_audit/`, and both digests are now explicitly attributed in `RING3D_AMENDMENT_V1.md`.
2. **`P2-2` (Monocyclic overlap diagnostic field in `cohort_lock.json`):** `stereo3d_cohort.py:1319` looked up the legacy split name `B_test` rather than M3D-23's `B_test_single` / `B_test_distractor`, leaving the auxiliary `shared_monocyclic_cores_*` diagnostic fields empty in `cohort_lock.json`. Independent recomputation confirmed `13` shared monocyclic cores with `A_anchor` and `4` with `A_cal` across the combined B test sets (explicitly permitted under the multiring exclusion rule; zero multiring collisions).
3. **`P2-3` (Untouched shard exhaustion clarification):** The deterministic scan exhausted all `56` untouched PubChem-124M shards (`shard_069..124`, `55,431,215` rows) with `450` eligible `ECFP4`-novel Cohort A pairs (below the early-stop threshold `580`, while fully satisfying the registered `160` calibration and `240` test pairs). Explicitly documented in `RING3D_AMENDMENT_V1.md`.

---

## 4. Verified Commit 2 Artifact Receipts

| Artifact | Verified SHA-256 |
|---|---|
| `experiments/molecular_3d_reconstructed/ring3d_amendment_sources.json` | `3629a61c75bb783b2071dd1cfc11272e0a9370396469635f2f24af108c51ea69` |
| `results/molecular_3d_reconstructed/ring3d01/dev_shards_excl_v2.json.gz` | `a2d9b716395225368fcb661d77b173e4c0169391ad73c2578cc5c636fd99b48c` |
| `results/molecular_3d_reconstructed/ring3d01/cohort_lock.json` | `3ade843a4d4d9fa6eabda5fa20ddc64e1e4a2f744cdc70aa53d1d59d5a74a9b1` |
| `results/molecular_3d_reconstructed/ring3d01/cohort_bundle.npz` (disk-preserved, gitignored `*.npz`) | `e6521e044dc3a66ef940b6adf366c8f5e2621844251f946eedcbc0e5e82d0bd3` |
