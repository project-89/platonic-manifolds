# M2D-L12 · Upgrading From Static Word-Bags to Our Real Pure-Physics ZeroNN Language Manifold

## Story Emerging from the Data

Code inspection of `M2D-L4..L10` revealed that those experiments never actually
used our real pure-physics ZeroNN language manifold. While the molecular graph was
settled using knob-free Coherence Capital physics, the language side silently fell
back to plain matrix factorization of a five-word neighbor table followed by
commutative word averaging.

Here we replaced that static word-bag stand-in with our **actual pure-physics
ZeroNN language geometry**—zero neural networks, zero gradient descent, zero LLM
weights—settling both sides with Coherence Capital and turning on our directional
speaking/listening fibers, non-Abelian orthogonal gauge rotations, fiber-bundle
topic/syntax split, active spherical relaxation, the billion-token multi-domain
Coherence Capital atlas, and living edge-plasticity context disambiguation.

**The verdict is mixed—and deeply clarifying:**

1. **Yes, real ZeroNN broke the bag-of-words word-order wall (Gate B1 passed—with
   a sharp caveat).** Where static word averaging necessarily collapsed *"the cat
   chased the dog"* onto *"the dog chased the cat"* and tied at exact chance on
   same-word chemistry sentences (*"present at ortho and absent from para"* vs.
   swapped), every order-sensitive ZeroNN mode separated the sentences cleanly and
   assigned held-out molecular pairs far above chance without hand-coded roles.
   However, our pre-registered reversed-clause check (*"absent from para and
   present at ortho"*) caught an essential boundary: the forward-preferring order
   arms won in the forward order and flipped symmetrically below chance when the
   clauses traded places, while the recency-ramped causal arms did the exact
   mirror image (below chance forward, strongly above chance reversed). Together,
   those mirror flips prove plain gauge/positional transport tracks **mention
   order** (early vs. late in the sentence), not full clause-order-invariant
   negation/role binding (which requires explicit clause-folding and reflection
   operators).
2. **Real ZeroNN systematically outperformed static SVD word-bags on unfamiliar
   wording and matched `Qwen2.5-7B`—yet still missed the full zero-shot transfer
   bar (Gate B2 failed).** Across every single Coherence Capital arm on both the
   100-million-token chemistry draws and the billion-token multi-domain atlas,
   zero-shot unfamiliar-wording accuracy climbed cleanly above chance, beat the old
   static word-bag and weighted-count baselines, and reversed below chance when we
   exchanged the calibration labels. Strikingly, pure-physics ZeroNN landed right
   alongside our frozen 7-billion-parameter LLM (`M2D-L11` Layer 21). Yet the effect
   size remained tiny (roughly one and a half percentage points above chance), too
   small to clear the strict reference-permutation test.
3. **Text-only definition matching jumped dramatically after centering, yet stayed
   incomplete (Gate B3 failed) and polysemy filtering alone did not unlock it.**
   After subtracting the shared sentence frame, our non-Abelian gauge + relaxation
   mode jumped more than twenty percentage points over static SVD and ranked first
   out of all six label mappings—matching `Qwen2.5-7B`. Uncentered raw accuracy
   still lagged on *para*, so the strict raw gate failed. Settling ring-filtered
   occurrences into the living bath (with real edge plasticity) moved couplings
   cleanly without disturbing anchors, yet equal-sized random subsamples performed
   just as well—showing that local five-token windows in research papers rarely
   spell out textbook definitions even after stripping *meta-analysis* pollution.
4. **An unexpected geometric discovery on the molecular side:** Even before any
   language entered, the 2D fingerprint-based molecular manifold did **not** arrange
   *ortho*, *meta*, and *para* on a straight line with *meta* in the middle.
   Instead, *meta* and *para* sit closest together while *ortho* stands out as the
   outlier—because a halogen directly adjacent to another substituent alters local
   two- and three-bond chemical neighborhoods far more strongly than shifting
   between the farther *meta* and *para* sites.

**What this tells us to try next:** Together with `M2D-L11`, both pure-physics
ZeroNN and a frozen 7B transformer stopped near the same modest ceiling on
zero-shot unfamiliar-wording transfer under our current calibration setup. Two
concrete **hypotheses** stand out for the next round: (a) composition-heavy
calibration prose may dilute the small ring-position subspace inside global 32D
rotations—testable directly by **subtracting partner molecules within each
scaffold** before alignment—and (b) explicit non-Abelian clause-folding plus
signed reflection operators may resolve the reversed-clause mention-order
symmetry exposed in B1.

---

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L12** · Locked pre-run commit
`d48774c4db6747093c2b967b468635e1a4a65539` · Corpus lock (`crosswidth_20261216/text/`)
manifest SHA-256 `f220c07b3ce0ef0588dcc95a6be32215be80909bb8b4e4cd5586e148b75f1667` ·
Zero neural networks · Zero SGD · Zero LLM weights ·
[Protocol](PROTOCOL.md) · [Summary JSON](../../results/molecular_2d_zeronn_true/summary.json) ·
[SHA-256 receipts](../../results/molecular_2d_zeronn_true/receipts.sha256).

* **Primary gate verdicts:** `gate_b1_raw_order = True`, `gate_b2_wording = False`,
  `gate_b3_text = False`.
* **Atlas physics verification (all 4 locked `100M` draws):**
  * `100a_chemistry`: `CC_dirJW` `p=0.5`, `pr_jw = 97.98`, `monotone_legal = True`, `2,000` gauge ops (`orth = 3.77e-14`, `comm_proc = 13.307`, `comm_ab = 5.11e-14`), `n_active_rows = 43,107`, `C_act_trace = 1.000000`.
  * `100b_chemistry`: `CC_dirJW` `p=0.5`, `pr_jw = 98.22`, `monotone_legal = True`, `2,000` gauge ops (`orth = 3.93e-14`, `comm_proc = 13.259`, `comm_ab = 4.83e-14`), `n_active_rows = 43,309`, `C_act_trace = 1.000000`.
  * `100a_general` / `100b_general`: `pr_jw = 97.50 / 98.30`, `monotone_legal = True`, `orth = 3.78e-14 / 3.79e-14`.
  * Relaxation telemetry: `100%` of rows moved with `0` energy increases across all relaxed modes (on the two `100M` chemistry draws: frozen-bath mean L2 displacement from SIF `0.0133–0.0137`, gauge relaxation mean displacement `0.0037–0.0041`, mean energy drop `-6.8e-6` to `-8.4e-6`; on `1B`: frozen-bath displacement `0.00529`, `cc_cov_trace = 1.000000`).
* **Exact historical reproduction check (`old_svd_bow`):** Reproduces historical
  `M2D-L9` (`71.67%` familiar ind / `94.22%` familiar ass / `48.95%` unfamiliar ind)
  and `M2D-L10` (`47.22%` raw / `39.44%` centered / `56.11%` supervised) to four
  decimal places.

### B1 · Breaking Figure 1's Bag-of-Words Wall (768 Held-Out `L8` Pairs, Raw Full Sentences)

| Arm (`100M` Chem A+B pooled, `1B`, or baseline) | `cos(cat,dog)` | `cos(Fig1)` | Fwd Ind [95% CI] | Fwd Ass | Rev Ind [95% CI] | Rev Ass |
|---|---:|---:|---:|---:|---:|---:|
| `old_svd_bow` / `cc_dirjw_sif` / `weighted_counts` | `1.00000` | `1.00000` | 50.00% [50.00, 50.00] | 50.00% | 50.00% [50.00, 50.00] | 50.00% |
| **`cc_fiber_bundle`** (`B ⊕ F` Procrustes) | `0.98029` | `0.98903` | **56.35%** [55.37, 57.36] | **76.04%** | 43.68% [42.64, 44.69] | 28.06% |
| `cc_procrustes_gauge_relax` ($O(128)$ + relax) | `0.96058` | `0.97806` | **58.92%** [57.85, 60.03] | **84.24%** | 39.23% [37.96, 40.43] | 17.64% |
| `cc_dirjw_ordered_uv` | `0.96325` | `0.99239` | **63.05%** [61.78, 64.36] | **88.61%** | 37.01% [35.71, 38.31] | 10.74% |
| `cc_fiber_bundle_identity` ($R = I$ recur.) | `0.99121` | `0.99820` | **66.67%** [65.36, 68.00] | **90.69%** | 33.14% [31.74, 34.47] | 8.66% |
| `cc_dirjw_ordered_causal` (recency ramp) | `0.97045` | `0.99192` | 30.27% [28.77, 31.74] | 5.60% | **69.86%** [68.39, 71.35] | **94.53%** |
| `1b_cc_ordered_uv_phase` (`1B` `CC_dirJW`) | `0.99692` | `0.99721` | **66.86%** [65.23, 68.55] | **90.89%** | 32.88% [31.25, 34.51] | 8.98% |
| `1b_cc_ordered_causal` (`1B` `CC_dirJW`) | `0.96299` | `0.99196` | 30.66% [29.04, 32.36] | 6.12% | **69.99%** [68.29, 71.68] | **94.53%** |

### B2 · Molecular → True ZeroNN on 900 Fresh `L9` Pairs (Chem A+B Pooled + `1B`)

| Arm | Fam Ind / Ass | `L9` Unfam Ind [95% CI] | `L9` Swap Ind | `L9` Desc Ind | Pooled `p_perm` |
|---|---:|---:|---:|---:|---:|
| `old_svd_bow` (historical L9 replay) | 71.67% / 94.22% | 48.95% [48.56, 49.34] | 51.04% | 49.88% | — |
| `weighted_counts` (historical L4/L9) | 70.72% / 94.22% | 48.92% [48.67, 49.17] | 51.00% | 50.06% | — |
| `cc_dirjw_sif` (`0` SVD) | 71.11% / 94.11% | 51.27% [50.91, 51.65] | 49.30% | 49.90% | — |
| `cc_dirjw_frozen_bath` | 71.14% / 94.11% | 51.29% [50.93, 51.67] | 49.26% | 49.90% | — |
| `cc_dirjw_ordered_causal` | 70.64% / 94.06% | 51.63% [51.26, 52.01] | 48.77% | 49.94% | — |
| **`cc_fiber_bundle`** (primary) | **71.17% / 94.11%** | **51.45%** [51.12, 51.78] | **48.95%** | 49.95% | `0.130` |
| `cc_fiber_bundle_permuted` (op null) | 71.11% / 94.11% | 50.18% [49.86, 50.50] | 49.42% | 49.92% | — |
| `cc_procrustes_gauge_relax` | 70.03% / 93.56% | 50.99% [50.66, 51.32] | 48.65% | 49.95% | `0.205` |
| `1b_cc_ordered_uv_phase` (`1B` `CC_dirJW`) | 71.11% / 94.44% | **51.56%** [51.03, 52.11] | **48.39%** | 49.97% | — |

* Paired diffs (`cc_fiber_bundle` on `L9` unfamiliar): `+2.50 pp [+2.06, +2.96]` vs. `old_svd_bow`; `+2.53 pp [+2.12, +2.94]` vs. `weighted_counts`. Gate B2 failed on two registered requirements: the `2–4` pooled contrast scored `48.33%` (against `53.42%` on `2–3` and `52.60%` on `3–4`), and the synchronized pooled permutation null across Chemistry A+B gave `p_perm = 0.130` (failing `<= 0.01`).

### B3, B4 & B5 · Text-Only Definitions (`L10`), Ring-Metric Geometry, and Living Context Disambiguation

| Arm (`L10` 15 Fresh Triplets) | Raw Acc (Rank) | Centered Acc (Rank) | Supervised Acc | Raw `O / M / P` |
|---|---:|---:|---:|---|
| `old_svd_bow` (historical) | 47.22% (4/6) | 39.44% (5/6) | 56.11% | 32 / 57 / 53% |
| `weighted_counts` (historical) | 50.00% (6/6) | 43.33% (6/6) | 62.22% | 40 / 57 / 53% |
| `cc_procrustes_gauge_relax` (Chem A+B) | 50.00% (5/6) | **61.11% (1/6)** | 51.67% | 58 / 50 / 42% |
| `cc_dirjw_ordered_uv` (Chem A+B) | **55.00% (1/6)** | 55.00% (2/6) | 54.44% | 58 / 62 / 45% |
| `cc_fiber_bundle` (Chem A+B) | 49.44% (5/6) | 56.11% (3/6) | 55.00% | 62 / 48 / 38% |
| `1b_cc_sif_consensus` / `frozen_bath` (`1B`) | **54.44% (1/6)** | 51.11% (3/6) | 51.11% | 70 / 53 / 40% |
| `100a_general__cc_fiber_bundle` | 53.33% (1/6) | **70.00% (1/6)** | 47.78% | 50 / 57 / 53% |

* **B4 1D Ring Metric (`d(ortho, para) > max(d(ortho, meta), d(meta, para))`):**
  * Molecular `l9_live_512d`: `d_om = 0.544`, `d_op = 0.492`, `d_mp = 0.324` (`False`: `ortho` is the outlier due to radius-2/3 circular fingerprint overlap; `l9_fixed_512d` identical pattern `False`).
  * Molecular `l9_desc_std` (all 15 standardized molecular descriptors): `d_om = 0.0198`, `d_mp = 0.0197`, `d_op = 0.0283` (`True`).
  * Language manifolds: `False` across all chemistry and `1B` static and gauge arms (familiar, bare, `L9`, `L10`), while isolated broader-science static controls satisfied the ordering.
* **B5 Context-Settled Disambiguation (exact cue-span masked, `0.0` anchor drift):**
  * `100a_chemistry` (`69` ortho / `58` meta / `100` para ring hits): Frozen insertion `L10 = 51.11%` (vs. random subsample `52.43 ± 3.81%`); Living CLR (`clr_motion = 0.0339`, `dK/dt ≠ 0`) `L10 = 50.00%` (vs. random `58.61 ± 5.38%`).
  * `100b_chemistry` (`60` ortho / `38` meta / `69` para ring hits): Frozen insertion `L10 = 47.78%` (`ring_between = False`, vs. random `51.87 ± 4.19%`); Living CLR (`clr_motion = 0.0329`, `dK/dt ≠ 0`) `L10 = 54.44%` (`ring_between = True`, vs. random `56.32 ± 4.11%`).

### Provenance & Replay

* Independent re-execution of `analyze.py` offline directly from `results/molecular_2d_zeronn_true/raw/` reproduced `summary.json` byte-for-byte.
* Full checksums sealed in `results/molecular_2d_zeronn_true/receipts.sha256`.
