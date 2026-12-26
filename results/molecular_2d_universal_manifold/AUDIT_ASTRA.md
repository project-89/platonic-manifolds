# Independent Post-Run Audit — M2D-L21 (Astra / `gpt-6.3-astra`)

- **Audit thread:** `[Astra Post-Run Audit: M2D-L21 (50K Universal Manifold, OLMo-2 + Qwen2.5)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A31be67ff-6ba8-4cbf-9c63-42174ec52409%3Adelegate-task%3A54ea36c1-3e5a-4e70-b9a9-b9825aa0656c)`
- **Evidence tier:** `PRELIMINARY / EXPLORATORY`
- **Verdict:** `FIX BEFORE COMMIT` (reporting & amendment disclosures only; **0 P0**, all numerical arrays, 6,720 transcripts, 13/13 archive receipts, 5/5 bundle manifest hashes, and byte-for-byte analyzer replay verified **PASS**; no GPU rerun required).

---

## Verbatim Audit Report

### Story & Verdict — FIX BEFORE COMMIT

The experiment asked whether one large molecular map could guide language models through both broad chemistry questions and subtle differences between nearly identical molecules. The underlying result is genuinely encouraging. Both models retained useful information about molecular structure, and the strongest ring-position results survived direct inspection of what the models actually wrote.

The broad chemistry result is more limited. Both models repeatedly coupled water affinity and nitrogen content into the same answer pattern, even when those properties should vary independently. The experiment therefore demonstrates meaningful steering while leaving independent control of those properties unresolved.

The numerical analysis reproduces. The report needs corrections to its scientific interpretation and disclosure of a changed execution rule before committing. Preserve the raw results and narrow the claims.

### Technical Details & Receipts

**P0 — None found.** No incorrect primary score computation, material parser inflation, or demonstrated split leakage.

1. **P1 — Qwen failed the original locked surgical generation preflight:**
   - Original `d9a0c1be` required `<= 2%` cached-vs-uncached token mismatches conditional on step-1 logit tolerance. Commit `3b29ef76` removed the mismatch ceiling (`42/480 = 8.75%` on Qwen surgical FG; `0/320` Qwen broad, `0/320` OLMo broad, `8/480 = 1.67%` OLMo surgical; Qwen surgical step-1 error `0.50 <= 1.25`).
   - `L21`'s amended formula is L20-inspired rather than identical to `L20`.
   - **Disposition (applied):** Retained Qwen's numerical `B3_fg` PASS and explicitly marked it as obtained under the **L20-inspired amended preflight** (`3b29ef76` / `80774ee7`), withdrawing any unqualified original-preregistration pass wording.

2. **P1 — Broad option-naming generation reversals are real but coupled:**
   - Independent inspection of all **66 distinct sentences across 6,720 archived generations** reproduced strict scores with zero false comparative, negation, or contradiction credits (all 5 ambiguous Qwen surgical layout responses properly marked as conflicts).
   - All 2,880 broad generations described non-aromatic, halogen-free molecules and coupled `polar <-> nitrogen-containing` and `nonpolar <-> nitrogen-free` (Qwen `swap_pol` flipped both on `98/160` rows; `swap_nitro` flipped both on `30/160` rows).
   - **Disposition (applied):** Disclosed this coupling explicitly in `RESULTS.md`, `README.md`, `main.tex`, and the interactive essay, and described both FG arms strictly as **option-naming direct generations**.

3. **P1 — Oracle diagnosis & graph-indicator scope:**
   - `oracle_16` injects ground-truth unit steering coordinates through the existing atlas/routing/wording channel (Qwen's pooled `50.0%` polarity conceals sharp template inversions: `0%, 93.75%, 100%, 6.25%`). Held-out molecular ridge-sign diagnostics reached `95.0%, 89.5%, 89.75%, 87.75%` across `A/P/N/X`, supporting a downstream transfer bottleneck without uniquely isolating euphemistic wording vs. subspace geometry.
   - `extract_elem_conj_features` contains declared graph-computed aromaticity, nitrogen, and halogen indicators matching the broad ground-truth attributes across all 800 broad molecules (zero text/labels/neural nets, zero split leakage).
   - **Disposition (applied):** Narrowed causal attribution and explicitly documented the declared pure-physics graph indicators.

4. **P1 — Comparators, scaffold counts, cohort reuse, and filtered structures:**
   - Paired L21-vs-L20 contrasts on identical test rows: vs. `unified_live`, OLMo `+0.96 pp [-1.33, +3.25]` and Qwen `+2.04 pp [+0.29, +3.71]`; vs. primary `stack_clause_routed`, OLMo `-0.92 pp [-3.08, +1.25]` and Qwen `+0.13 pp [-1.21, +1.46]`. Cross-family superiority over bespoke maps is unsupported; matched-performance / Qwen-unified gain wording applied.
   - Broad test cohort = `400` unseen molecules (`285` unique nonempty ordinary Murcko scaffolds + `115` empty-scaffold/acyclic molecules); surgical cohort explicitly reuses sealed `M2D-L20` test twins; 50,000 anchors described as `50,000` filtered PubChem structures (including 1 carbon-free entry).
   - OLMo's `28/40` diagnostic (`17/40` primary) `ortho/para` count is for **layout alone** (`10/40` diagnostic and `7/40` primary had all 3 traits correct on both members; `0` `meta` answers in primary); all `53/240` Qwen primary exact hits were pyridine-labeled.
   - **Disposition (applied):** All wording updated across `RESULTS.md`, `README.md`, `main.tex`, and the interactive essay.

5. **P2 precision items (all 5 applied):**
   - `device_vs_numpy_disp_err <= 1.014e-6` (`1.013e-6`).
   - Explained exported-bundle provenance (`meta_qwen7.json` logs bundle lock commit `d9a0c1be` while runner hash matches `80774ee7`, and `dirty: false` inherits bundle provenance).
   - Reported per-variant surgical calibration CV (`88.67 / 89.17 / 88.00%` Ring, `99.33 / 99.33 / 99.17%` Layout_ind, `100.0%` Layout_pair).
   - Described `G_LIVE = PARITY` as **no resolved difference** (rather than formal statistical equivalence).
   - Scoped the Benchmark A routing advantage (`+6.00 pp [4.19, 7.81]` OLMo, `+1.63 pp [0.25, 2.94]` Qwen) strictly to within-Benchmark A rather than isolating axis count across distinct tasks/cohorts.

### Independent Replay Receipts

- Archive receipts verified `13/13`; sealed bundle manifest verified `5/5`; in-memory analyzer reproduced `summary.json` (`b82a071cd70b1c9bed6128ae7074d7f0175b43ff5cf4b434af44562bda711adb`) byte-for-byte.
- OLMo runner SHA-256: `be9d3375d315a08e04540866ab357c78fadda28608715289bd1e799cf0d95fa1` (`d9a0c1be`).
- Qwen runner SHA-256: `aff5072d4371dc993d0f7f8c15aa8648b1b0a4dfdae66adff0b571e0dcb335fa` (`80774ee7`).
