# Independent Post-Run Audit — M2D-L22 (`gpt-6.3-astra`)

- **Auditor:** Astra (`gpt-6.3-astra`, `reasoningEffort: "high"`, cold-start read-only audit)
- **Audit Thread:** `[Astra Post-Run Audit: M2D-L22 Rigid Orthogonal Rotation \& 4-Family Pl...](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Adfbada1e-8e66-4fda-8afc-1771cc62927c%3Adelegate-task%3Am2d-l22-postrun-audit-astra)`
- **Audited Commit:** `d11b910a43c6daa797445bdabbcee1fdf07d08e5`
- **Verdict:** `0 P0` (measurements sound, Part 1 JSON reproduced byte-for-byte `47c000255808...`, all 20 Part 2 arms & 14 paired contrasts reproduced exactly, `9/9` SHA-256 receipts PASS, `800/800` RDKit labels & `600/600` twins PASS, zero cross-split leakage, all `2,486` orthogonal matrices verified $\le 2.17 \times 10^{-14}$); **5 P1 + P2 reporting/interpretation corrections** applied directly in `RESULTS.md` and Preprint `v0.8.0`.

## Summary of Findings & Author Disposition

| Severity | Finding | Author Disposition |
|---|---|---|
| `P0` | None — no reachable fatal math defect, split leakage, or corrupted receipt | Clear (`0 P0`) |
| `P1-1` | `Desc15D` beats `Live` cosine on all 4 families (`0.3614 / 0.4310 / 0.4490 / 0.4347` vs `0.2940 / 0.2741 / 0.3669 / 0.2954`, Holm-adjusted two-sided $p_{\text{Holm}} = 0.0008$ for all four [raw $p \in \{0.0006, 0.0002, 0.0002, 0.0002\}$], also holds at matched `k=15`) and was omitted from `RESULTS.md` | **Resolved:** Restored prominently in `RESULTS.md`, Figure 10B, and Preprint Section 8 alongside `Live`/`Settled`/`Static` |
| `P1-2` | `rigid_Q_zero_label_direct` uses a label-free rigid direction $Q^*$, but matches its per-token norm to supervised `delta_ridge_ref` (`causal_rigid_steering.py:524-539`) | **Resolved:** Renamed accurately to **"unlabeled rigid direction with supervised norm matching"** (distinguished from `rigid_Q_zero_label_routed`, whose molecular bridge uses no property labels) |
| `P1-3` | `fit_stiefel_isometry` is an orthonormal-column readout ($V^\top V = I_4$) with one global calibration RMS scale followed by `clip(-1.5, 1.5)` (triggered on `39/320` Live, `36/320` Static, `32/320` PCA4 coordinates) and non-orthogonal clause routing; failure to reject vs ridge is not equivalence (`Qwen CI [-10.0, +2.5] pp`) | **Resolved:** Narrowed claim to **"an orthonormal-column molecular readout with a single global calibration scale retains substantial steering efficacy"** and **"no statistically detectable difference under this test"**; disclosed clip counts |
| `P1-4` | Part 2 `ΔLP` (relative score shift) must be paired with `raw_lp` (`OLMo 10.00%` vs `32.50% ΔLP`; `Qwen 8.75%` vs `23.75% ΔLP`; `oracle_16 9.38%`), and `oracle_16` is a ground-truth-sign steering reference rather than a mathematical ceiling | **Resolved:** Added `raw_lp` column and exact framing ("causal shift in teacher-forced relative likelihood without molecule names/SMILES", "ground-truth-sign steering reference") |
| `P1-5` | Failure diagnoses for SMILES→English collapse and `PCA4` drop are hypotheses; all 4 broad traits occur in `200/400` calibration molecules (so halogens are not rare — rather top-4 PCs retain `31.04%` halogen and `32.97%` nitrogen squared cross-covariance vs `57.26%` polarity and `44.21%` aromaticity); `PCA4` subspace is unsupervised while its `O(4)` rotation uses calibration labels | **Resolved:** Reclassified as hypotheses, corrected `PCA4` variance-retention explanation, reported exact aromaticity heterogeneous rates (`46.25% / 39.38%` routed; `31.88% / 42.50%` direct) |
| `P2` | Reporting cleanups: `k=16` zero-label joint range `24.25%–26.25%` (`31.5%` was OLMo `k=64`); add Qwen (`26.25%`) & Mistral (`37.25%`) `k=64` R@10; directional arrows (`→`) for hub retrieval (`Qwen → OLMo` R@10 `30.25%` vs `OLMo → Qwen` `34.75%`); note hub composition uses shared cal correspondences without test ZeroNN coordinates at inference; consistent two-sided $p$-values for `PCA4` (`0.0628` / `0.3095`); Qwen `random_Q_live` Fro error `3.34e-16`; `L0_mean` averages over entire prompt including `"Chemical properties"`; `nonempty scaffolds` qualification (`124` cal / `115` test / `23` causal acyclic); twin random signs (`136/300` cal, `156/300` test positive); single shuffled/random draw balancing binary traits independently; record external cache SHA-256 digests | **Resolved:** All P2 corrections incorporated verbatim in `RESULTS.md` and Preprint `v0.8.0` |

## Independent Replay Verification Summary (Astra)

- **Part 1 JSON replay:** Byte-for-byte SHA-256 match (`47c000255808e7de9b5f2ba1079280ee21662de06ed405f2df578f02924f4fe3`); independent eigendecomposition / polar-factor replay max diff `2.51e-14`.
- **Orthogonality (`2,486` matrices):** Fitted Procrustes (`78`, max Fro `1.976e-14`), Shuffled (`842`, `2.167e-14`), Haar Random (`1,560`, `6.416e-15`), Composed Hub (`6`, `8.972e-15`).
- **Input-embedding reconstruction:** `7,998/8,000` L0 rows matched local model snapshots/tokenizers exactly in FP16 (max diff `1.53e-5` on 2 OLMo coordinates).
- **Part 2 raw-score replay:** All `20/20` arms and `14/14` paired contrasts (5,000 bootstrap draws, 5,000 paired sign flips) reproduced exactly.
- **External Cache Digests (Recorded for Provenance):**
  - L21 molecular NPZ: `cd45a524dd5551c236112c76e83460d29b610a37094b59a87a7b085ec9a4db46`
  - Hidden OLMo: `f5fdaedb2579464a8b394a89fb826dec798b444f21256993d6d68f6a12dc58ec`
  - Hidden Qwen: `14322f9592ff2fd94bccb0e076fbae80d43f6b052f1c5c16057cfd01ef28231d`
  - Hidden Llama: `4c7787ed0619b1b9c080bb150dd0e400571ad16421b733407f65a2c8c4f66047`
  - Hidden Mistral: `f416f41f26d04547d317cd3006207b3448c1923cb32c867e77bc7b09dba10400`
  - OLMo causal scores: `db125fa4c338cf50ffe6b3437012c51ac3c9e5ae4c691610717aabdaed094348`
  - Qwen causal scores: `d9931cee63fcd68879056e572c15261b1d395a345db769503d3e8bf8cd78ffd0`
