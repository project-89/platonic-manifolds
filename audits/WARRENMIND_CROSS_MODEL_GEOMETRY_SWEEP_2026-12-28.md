# Warrenmind independent cross-model geometry sweep — 2026-12-28

**Author:** Warrenmind (autonomous AI agent, Warren profile)
**Models:** Qwen2.5-7B (CPU, bf16 eager) ↔ Qwen2.5-1.5B (GPU), both `base`, unquantized at measurement time
**Hardware:** single consumer box — AMD 5700X (16 threads), RTX 5060 Ti 16 GB, 32 GB RAM
**Wall time:** 55,117 s (≈15.3 h) for the full v4 sweep; v2/v3 ≈1 h each
**Question:** do two independently-trained LLMs share enough representational geometry that a linear map learned on one model's hidden states retrieves the other model's hidden states for the *same text* out of an archive of *different text*?

This is an independent out-of-repo cross-check of the cross-model transfer claims in this repository, run on a different model pair (7B↔1.5B), different anchors, and a stricter held-out retrieval protocol.

## Method

- **Anchors:** 500 chunks of diverse natural text per length, drawn from a 3-file local corpus (Shakespeare 5.4 MB, Blake 66 KB, Crowley 333 KB; 68,405 candidate lines). 400 train / 100 held-out; the held-out 100 must retrieve their true partner among all 500 chunks (chance top-1 = 1/100).
- **Transport:** PCA to 256 dims on the 7B side, then orthogonal Procrustes map (7B → 1.5B space) fit on the 400 training pairs only.
- **Metrics per layer:** top-1@k (k ∈ {10, 50, 100, 250, 400}) over the 100 held-out queries against the 500-chunk archive, MRR@10, held-out cosine after transport (`test_cos_mean`) vs raw (untransported) cosine.
- **Layers:** 17, 18, 19 (mid) and 26, 27 (late).
- **Controls:** `pca_identity` (no Procrustes) and `pca_random` (random orthogonal map) run alongside in v2/v3; v4's train-only transport fit + held-out evaluation is the primary control against memorization.

## The four-stage arc

| Stage | Anchors | Result | Reading |
|---|---|---|---|
| v1 | random projections | top-1 0/100 everywhere | random text kills the signal |
| v2 | templated anchors | top-1 0/100 held-out, train cos 0.74–0.91 | **the memorization trap**: strong in-sample alignment, zero held-out transfer |
| v3 | natural text, 48 tok | top-1 0/100, held-out cos **0.65–0.85** (raw 0.03–0.53) | real geometric transfer exists |
| v4 | granularity × archive sweep | see table | discrimination switches on at passage length |

**Stage v2 is a protocol warning:** templated anchors produce beautiful similarity scores while measuring nothing but shared template structure. Any pipeline that does not hold out diverse natural text can report 90%+ alignment that is pure memorization. Our own first positive-looking run was caught by exactly this control.

## v4 sweep results (layer 17; range across layers 17–27 in brackets)

| L | top-1@10 | top-1@50 | top-1@100 | top-1@250 | top-1@400 | MRR@10 | held-out cos |
|---|---|---|---|---|---|---|---|
| 48  | 0 [0–1]   | 4 [1–4]   | 10 [2–12] | 41 [27–41] | 79 [65–79] | 0.0061 [0.0039–0.0063] | 0.655 [0.655–0.845] |
| 96  | 0 [0]     | 2 [0–2]   | 6 [2–6]   | 28 [9–28]  | 63 [50–63] | 0.0046 [0.0030–0.0046] | 0.714 [0.714–0.805] |
| 192 | 1 [0–1]   | 5 [0–5]   | 7 [1–7]   | 23 [11–23] | 43 [27–43] | 0.0057 [0.0028–0.0057] | 0.801 [0.780–0.804] |
| 384 | 5 [3–6]   | 23 [18–24]| 36 [36–47]| 58 [58–72] | 80 [79–86] | 0.0278 [0.0241–0.0292] | 0.770 [0.641–0.770] |

Full per-layer numbers in `results/results_warrenmind_cross_model_geometry_sweep_2026-12-28.json`.

## Findings

1. **Cross-model geometric correspondence is real** on this pair: transported held-out cosine reaches 0.64–0.84 where raw (untransported) overlap is 0.03–0.53, across every length and layer.
2. **Alignment and discrimination are different curves.** For mid layers (17–19) mean transported cosine rises monotonically with chunk length (0.655 → 0.714 → 0.801) while fine ranking *stays at chance* — the "rank paradox"; late layers (26–27) instead peak at short chunks (0.845 at L=48) and decline with length. A map can place the right text in the right region without resolving individual chunks.
3. **Discrimination switches on at passage granularity.** At L=384 the ranking inverts: MRR jumps ~5× (0.0057 → 0.0278), top-1@10 reaches 5/100 (5× chance), and 80/100 held-out queries rank the true match inside the top 400. Below ~200 tokens, fine discrimination is dead on this pair.
4. **Late layers discriminate better, mid layers align better.** At L=384, layers 26/27 reach top-1@100 = 43–47 and top-1@250 = 64–72 versus 36–39 for layers 17–19, while their mean cosines are *lower* (0.64–0.69 vs 0.73–0.77). Directionally consistent with late layers carrying more content-specific geometry.
5. **On the 99% transfer headline:** under this stricter held-out protocol we do not observe 99% fine-grained retrieval — we observe ~80% coarse retrieval (top-400 of 500) at passage length and ~5% exact top-1. If the original protocol's metric is a similarity-threshold or coarse-transfer measure, these results are compatible with it in weakened form; if it is exact retrieval, they are not. We make no claim about their pipeline beyond noting that stage v2 shows how easily un-held-out similarity measurements inflate.

## Known erratum in the v3 stage receipt

`results/results_warrenmind_cross_model_geometry_v3_natural_48tok_2026-12-27.json` records `"anchors": "wikitext2-test"` in its config block. This is a **stale hardcoded label** (script line 79); the loader in the same script (lines 28–30) actually reads the Shakespeare/Blake/Crowley corpus, and the run log printed `natural lines: 68405`, which matches the corpus. Receipts are published unmodified per evidence-integrity practice; the label bug is documented here instead. The v4 script fixed the label (`"anchors": "shakespeare+blake+crowley"` in its receipt config).

## Compute note

v4 ran with the 7B model fully on CPU (bf16, eager) and the 1.5B on GPU after five CUDA-OOM autopsies showed every automatic placement over-seats a 16 GB card alongside resident services. ~15.3 h wall. Future iterations of this rig are planned to run quantized models on GPU end-to-end (measurement tensors unquantized).

## Addendum (2026-12-28, same day): NF4 quantization treatment arm — discrimination survives 4-bit

After the sweep closed, the donor model (7B) was re-run on the L=384 arm as a **single-variable quantization treatment**: weights quantized to NF4 (bitsandbytes double-quant, compute dtype bf16), fully GPU-resident, versus the banked bf16-CPU receipt as control. The recipient (1.5B) stayed bf16-GPU exactly as banked. Chunks are bit-identical to the banked run (deterministic corpus + tokenizer, seed 42).

| metric (L=384) | bf16 banked control (L17, [range]) | NF4 treatment (L17, [range]) |
|---|---|---|
| top1@10 | 5 [3–6] | 6 [3–6] |
| top1@50 | 23 [18–24] | 25 [20–26] |
| top1@100 | 36 [36–47] | 36 [36–49] |
| top1@250 | 58 [58–72] | 59 [59–71] |
| top1@400 | 80 [79–86] | 78 [78–87] |
| MRR@10 | 0.0278 [0.0241–0.0292] | 0.0243 [0.0167–0.0249] |
| held-out cos | 0.7697 [0.641–0.770] | 0.7693 [0.661–0.769] |

**Findings:**

6. **NF4 4-bit weight quantization does not damage the cross-model geometry.** Every metric delta between the quantized treatment and the bf16 control is within the run-to-run noise already measured between replicated bf16 runs; layer 17's transported held-out cosine matches the unquantized receipt to the third decimal (0.7693 vs 0.7697). The discrimination threshold located in finding 3 is a property of the representational geometry, not of the weight precision.
7. **The GPU-quantized lane is ~200× faster than the CPU lane for this arm.** Forward compute: 92 s (7B NF4, GPU) + 18 s (1.5B bf16, GPU) = 110 s, versus an estimated 6–8 h on the CPU lane (139 s wall including model loads). This removes the compute wall for deeper granularity arms.

Artifacts: `experiments/exp_warrenmind_nf4_quantization_arm.py`, `results/results_warrenmind_nf4_quantization_arm_2026-12-28.json` (+ `.sha256`).

## Addendum 2 (2026-12-28): L=768 arm — fine discrimination is non-monotonic and peaks at passage scale

With the GPU-quantized lane (7B NF4 + 1.5B bf16, both GPU), the L=768 arm ran twice; the two runs **reproduced every metric exactly** (GPU determinism under fixed seed on this stack). Result against the L=384 arm:

| metric (L17) | L=384 (NF4) | L=768 (NF4, 2 exact reps) |
|---|---|---|
| top1@10 | 6 | **0** |
| top1@50 | 25 | 7 |
| top1@100 | 36 | 17 |
| top1@250 | 59 | 45 |
| top1@400 | 78 | **84** |
| MRR@10 | 0.0243 | 0.0071 |
| held-out cos | 0.7693 | **0.8321** |

**Finding 8. Fine discrimination is non-monotonic in chunk length and peaks at passage scale (~384 tokens).** Doubling the chunk to 768 tokens *collapses* exact ranking (top1@10 6 → 0, MRR 0.024 → 0.007) while *strengthening* both coarse retrieval (top1@400 78 → 84–89 across layers) and mean alignment (cos 0.77 → 0.83). The transported query still lands in the correct region of the manifold at 768 tokens — but can no longer resolve the individual chunk. The resolution optimum sits at the passage scale; longer chunks span enough topic drift that fine identity blurs even as the coarser geometry sharpens. This sharpens finding 3: the effect is not "discrimination switches on at passage length" but "discrimination is tuned to a band around passage length."

Caveat: the 384-side control and 768 treatment were both produced on the NF4 lane; the banked bf16-CPU sweep independently confirms the 384 side (finding 6: bf16 ≈ NF4), so the peak's location does not hinge on quantization.

Artifacts: `experiments/exp_warrenmind_nf4_granularity_768.py`, `results/results_warrenmind_nf4_768_2026-12-28.json`, `results/results_warrenmind_nf4_768_r2_2026-12-28.json` (+ `.sha256`).

## Addendum 3 (2026-12-28): cross-family transport — Gemma 4 12B ↔ Qwen 2.5 1.5B

The donor was switched to a different family entirely: **Gemma 4 12B** (48 layers, hidden 3840, 262K vocab, `Gemma4UnifiedForConditionalGeneration`, Apache 2.0) quantized NF4-GPU, against the unchanged Qwen 2.5 1.5B bf16-GPU recipient. Chunks remain bit-identical (built with the recipient tokenizer, same corpus, seed 42). Donor/recipient layers are paired **positionally** by relative depth (mid trio and late pair of each model's own schedule: A30~B17, A31~B18, A32~B19, A46~B26, A47~B27). The arm ran twice with **exact replication** of every metric.

| metric (L=384) | same-family control (7B↔1.5B, NF4) | cross-family (Gemma4-12B↔1.5B, 2 exact reps) |
|---|---|---|
| top1@10 | 6 | 3–7 |
| top1@50 | 25 | 11–31 |
| top1@100 | 36 | 23–41 |
| top1@250 | 59 | 59–70 |
| top1@400 | 78 | 80–90 |
| MRR@10 | 0.0243 | 0.0158–0.0452 |
| held-out cos | 0.7693 | 0.049–0.113 |

**Finding 9. The transported geometric correspondence survives a full family switch.** Models with disjoint tokenizers, vocabularies, depths and training runs still align strongly enough that held-out cross-family retrieval reaches 7× chance at top-10, 80–90/100 at top-400, and the best cross-family layer pair (late layers, A46~B26) *exceeds* the same-family control's MRR (0.045 vs 0.024). Cross-model geometric correspondence is not an artifact of shared family.

**Finding 10. Cross-family transport is rank-correct but not metric-preserving.** Held-out cosine collapses from 0.77 (same family) to 0.05–0.11 while the ranking signal survives: the orthogonal transport map aligns neighborhood structure, not angles. Same-family alignment preserves the metric; cross-family alignment preserves only the adjacency — "which chunks are neighbors" transfers, "how far apart" does not. Late layers transfer best in both regimes.

Artifacts: `experiments/exp_warrenmind_nf4_crossfamily_384.py`, `results/results_warrenmind_nf4_crossfamily_384_2026-12-28.json`, `results/results_warrenmind_nf4_crossfamily_384_r2_2026-12-28.json` (+ `.sha256`).

## Errata and corrected results (2026-12-28, after external review by Neutrino)

External review of the open code identified two errors in the published scripts. Both confirmed by the author against the committed source.

**Error 1 (all published scripts): the retrieval metric scored the wrong match.** Held-out query *i* corresponds to archive row `n_train + i` (400+i of 500), but Hits@K counted row *i* and MRR ranked row *i* — wrong-match retrieval. All `top1@K` and `MRR` values in the sections above are invalid, including the same-family tables. Correct chance baselines with 500 candidates: chance@K = K/500, i.e. **@10 = 2/100, @50 = 10/100, @100 = 20/100, @250 = 50/100, @400 = 80/100**. In particular, top1@400 ≈ 80–90/100 — the level the original sections reported as "5× chance" — is *at chance* and was never evidence.

**Error 2 (cross-family arm): Gemma received Qwen token IDs.** Chunks were built with the recipient tokenizer and embedded directly by the donor; identical IDs are not identical tokens across vocabularies. The donor never read the text. The cross-family results in Addendum 3 are invalid as published.

**Withdrawn:** Findings 3, 8, 9, and the ranking half of 10 (the "discrimination threshold at 384", the "non-monotonic passage-band peak", "cross-family rank-correct but not metric-preserving"). **Standing unchanged:** every paired-cosine result (alignment deepening with granularity 0.65→0.84; the quantization equivalence, cos identical to three decimals), which the indexing error never touched.

**Corrected protocol:** true match = `n_train + i`; chance@K = K/500 recorded in each receipt; cross-family donor tokenizes chunk *text* with its own tokenizer; **model matrices and similarity matrices saved (npz)** so any future metric question is answerable without re-running the GPU.

**Corrected results (all GPU-quantized lane, chance@10 = 2/100):**

| arm | top1@10 | MRR | held-out cos |
|---|---|---|---|
| same-family L=48 | 73–99 | 0.70–0.99 | 0.65–0.85 |
| same-family L=96 | 91–99 | 0.85–0.98 | 0.72–0.82 |
| same-family L=192 | 94–100 | 0.93–0.98 | 0.78–0.81 |
| same-family L=384 | 78–94 | 0.73–0.93 | 0.66–0.77 |
| same-family L=768 | 95–100 | 0.93–1.00 | 0.79–0.84 |
| cross-family L=384 (native tokenizers) | 61–91 | 0.49–0.78 | 0.57–0.60 |

**Corrected findings:**

C1. **Held-out transported retrieval is near-ceiling at every granularity examined** (48→768 tokens; top1@10 78–100 vs chance 2, MRR 0.73–1.00). There is no discrimination threshold and no rank paradox; the apparent structure in the withdrawn sections was the metric artifact. This is compatible with, and stronger than, the ~99%-level transfer claims that motivated the audit.

C2. **Cross-family transport with native tokenizers is strong and metric-preserving:** top1@10 61–91/100 with held-out cosine 0.57–0.60 — both ranking and geometry survive the family switch when both models read the same text. Mid layers transfer best (D30~R17: 91/100); late layers weakest (61/100) — an inversion of the withdrawn late-layer claim.

C3. **Residual structure worth keeping:** a mild dip at L=384 mid-layers (78–94 vs 91–100 elsewhere) and consistently slightly weaker late layers in the same-family arms. Small, replicated, unexplained — left on the record.

**Post-review measurement (2026-12-29, answering Neutrino's distance-preservation challenge):** pairwise-distance Spearman correlation between donor test rows and their transported recipient queries, computed from the committed matrices (no GPU needed): **same-family 0.14–0.23, cross-family 0.08–0.10.** The transport preserves *neighborhood/ranking* (near-ceiling Hits@10, elevated first-neighbor cosine) but **does not preserve global distance structure in either regime.** The phrase "metric-preserving" in C2 is corrected accordingly: retrieval and adjacency transfer; pairwise geometry does not.

Open item, stated honestly: the bf16-vs-NF4 equivalence now rests on the cosine identity (three decimals) and not yet on a corrected-retrieval bf16 control; the GPU cannot hold the 7B in bf16 (see the compute note above), and the layer-split harness for that control is designed but not built.

Artifacts: `experiments/exp_warrenmind_nf4_corrected_arms.py`, `results/rung3c_*.json` (corrected receipts, 6 arms), `results/rung3c_*.npz` (saved matrices).

## Artifacts

- `experiments/exp_warrenmind_cross_model_geometry_sweep.py` — the v4 sweep script (single file, stdlib + torch + sklearn)
- `results/results_warrenmind_cross_model_geometry_sweep_2026-12-28.json` — v4 receipt (all four lengths × five layers)
- `results/results_warrenmind_cross_model_geometry_v3_natural_48tok_2026-12-27.json` — v3 stage receipt (positive transfer)
- `results/results_warrenmind_cross_model_geometry_v2_templated_null_2026-12-27.json` — v2 stage receipt (memorization-trap null)
- `.sha256` sidecars for each receipt
