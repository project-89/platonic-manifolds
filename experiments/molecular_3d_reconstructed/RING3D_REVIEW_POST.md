# M3D-23 (`ring3d01`) — Independent Post-Run Audit Record

- **Reviewer:** Independent read-only cold-start post-run audit by Codex / `gpt-6.3-astra` (`reasoningEffort=xhigh`)
- **Audit Thread:** `[Astra Post-Run Independent Audit of M3D-23 (ring3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ae61bb1c2-4402-4e52-9d21-755af3a8a294%3Adelegate-task%3Am3d23-astra-postrun-audit-001)`
- **Verified Commit 1:** `d3c01013fc4bf83d13dae0d6b4794144f437acdb`
- **Verified Commit 2 (`HEAD` at audit time):** `4821ca9a600b42f04aba4e7dac71682063a044d7` (direct child of Commit 1; `0` modified tracked files)
- **Evidence Ceiling:** **`PRELIMINARY / EXPLORATORY`**
- **Final Verdict:** **`PASS for result integrity`** (`0 P0 / 0 P1`; all `6/6` Holm-6 gate verdicts independently reproduced; byte-for-byte replay verified under `-B -O`)

---

## 1. Plain-English Takeaway

Astra independently verified the complete custody chain, regenerated molecular conformers from scratch (250 single-target ring pairs, 200 independent-conformer chiral pairs, and a 24-pair alkene sample — max discrepancy `0.0`), cross-checked the normal-bundle resolvent score with an independent eigenspace implementation across 2,000 ring conformers (`max diff = 1.39e-15`), recomputed every statistical gate and causal control directly from the raw bundles, and verified byte-for-byte replay of `summary.json`, `comparison.html`, and all `11/11` receipts. Zero blocking scientific defects were found. All four passes (`G2`, `G3`, `G4`, `G5`) and both honest nulls (`G1`, `G6`) stand, alongside six explicit scientific boundary caveats preserved verbatim in `RING3D_RESULTS.md`.

---

## 2. Independent Verification Matrix

| Audit Area | Independent Verification Outcome | Status |
|---|---|---|
| Git Custody | Commit 2 (`4821ca9a...`) direct parent Commit 1 (`d3c01013...`), `0` modified tracked files | PASS |
| Cryptographic Receipts | `23/23` Commit-1 inputs, `11/11` `receipts.sha256`, `5/5` summary custody digests, `21/21` M3D-22 seals, `27/27` M3D-23 seals, `85/85` cached PubChem shards | PASS |
| Optimized Deterministic Replay | `ring3d_analyze.py --verify` under Python 3.11.7 / RDKit 2025.09.1 / `-B -O` matched `summary.json` & `comparison.html` byte-for-byte | PASS |
| Independent Geometry & Conformer Replay | Regenerated `250` B-ring pairs, `200` C-chiral pairs, `24` A-alkene pairs (`0.0` max error); independent eigenspace normal-bundle scorer agreed across `2,000` ring conformers within `1.39e-15` | PASS |
| Gate Verdicts (`Holm-6`, `alpha = 0.05`) | `G1 FAIL (1.0)`, `G2 PASS (0.0006)`, `G3 PASS (0.0006)`, `G4 PASS (0.0006)`, `G5 PASS (0.04691)`, `G6 FAIL (1.0)` — `6/6` exact match | PASS |
| Causal & Symmetry Controls | `0.0` GPU zero-hook/pre-colon/prefix-vs-post/tile-spread errors, `0/240` dynamic routing fallbacks, `1.0/1.0` exchange sums, `0.0` mirror/odd/Blind-2D residuals, `<= 1.34e-15` mean-alignment pair invariance | PASS |
| Living CLR Equilibrium Check (`G6`) | Independently integrated trajectory matched `w_end = [0.19936, 0.19930, 0.19936, 0.20220, 0.19977]`; confirmed centered predictive gradient (`+3.41567e-4`) vs richness gradient (`-3.41529e-4`, net `+3.74e-8`) | PASS |
| Path Hygiene | `0` workstation-path hits across `summary.json`, `comparison.html`, `gpu_meta.json`, `receipts.sha256` | PASS |

---

## 3. Custody Limitations Noted Verbatim

- NPZ bundles (`cohort_bundle.npz`, `raw_gpu_qwen.npz`, `raw_gpu_olmo2.npz`) are covered by the repository's `.gitignore` rule for `*.npz` and preserved locally on disk with verified SHA-256 digests recorded in `cohort_lock.json`, `summary.json`, `receipts.sha256`, and `RING3D_RESULTS.md`.
- The independent post-run audit verified all downloaded hashes, molecular regeneration, independent statistical re-computation, and byte-exact offline replay, without re-executing Colab GPU inference, independently inspecting Colab VM termination, or re-mining the 55.4M-row PubChem corpus.
