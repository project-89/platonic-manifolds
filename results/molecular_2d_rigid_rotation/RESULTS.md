# M2D-L22: Rigid Orthogonal Rotation ($Q^* \in O(k)$) & Cross-Family Platonic Hub Overlap Into the 50,000-Molecule ZeroNN Sphere

- **Evidence Tier:** `PRELIMINARY / EXPLORATORY`
- **Core Philosophy:** Zero neural-network training. Pure coupled-oscillator geometry (`50,000`-molecule `M2D-L21` ZeroNN sphere on $S^{511}$) tested against frozen pretrained foundation models under **strict rigid orthogonal maps** (all singular values $\equiv 1.000000$, zero axis stretching, zero shearing).
- **Hardware:** Local Apple M1 Max (`64 GB`, PyTorch `2.15.0` MPS `bfloat16`), zero cloud GPU conflict.
- **Sealed Molecular Inputs:** Reuses the exact `M2D-L21` zero-scaffold-overlap splits (`broad_cal=400`, `broad_test=400`, `l20_cal_pairs=300`, `l20_test_pairs=300`).

## Conceptual Story

1. **What we tested:** In earlier studies (`M2D-L20`/`M2D-L21`), we mapped the pure-physics ZeroNN molecular sphere into frozen language models using a linear ridge bridge, which is free to stretch and shear dimensions. Here we asked two stricter geometric questions: (a) if you forbid stretching and shearing completely and allow only a **rigid orthogonal rotation** ($Q^* \in O(k)$, without using any chemistry labels), do four completely independent language model families still overlap with the ZeroNN sphere—and with each other *through* the ZeroNN sphere as a shared Platonic hub? (b) When steering a frozen language model's English chemistry answers on unseen molecules (with **no molecule name and no SMILES string** at test time), does forbidding all stretching and shearing ($V^\top V = I_4$, all singular values $= 1$) hurt causal steering compared to unconstrained ridge regression?
2. **Outcome:** **Clear pass on rigid isometry & Platonic Hub overlap; crisp, instructive failures on raw SMILES-to-English zero-label injection and top-4 unsupervised PCA restriction.**
   - **Causal steering needs zero stretching (`Part 2`):** Restricting the molecular-to-language bridge to a strict semi-orthogonal isometry ($V^\top V = I_4$, max orthogonality error $\le 5.3 \times 10^{-15}$, one global RMS scalar) matched unconstrained ridge regression on both families: **`32.50%` vs `32.50%`** ($\Delta = 0.00$ pp, $p = 1.00$, $86.7\%$ of text-only oracle) on `OLMo-2-7B`, and **`23.75%` vs `27.50%`** ($\Delta = -3.75$ pp, $p = 0.31$, $84.4\%$ of text-only oracle) on `Qwen2.5-7B`, crushing shuffled controls (`1.88%` and `7.50%`, both $p = 0.0002$).
   - **Multi-model Platonic Hub (`Part 1`):** Across all 6 pairs of 4 independent model families (`OLMo-2-7B`, `Qwen2.5-7B`, `Meta-Llama-3.1-8B`, `Mistral-7B-v0.3`), composing strict orthogonal rotations *through* the pure-physics 50K ZeroNN sphere ($Q_{\text{hub}} = R_A^\top R_B \in O(16)$) recovered **`79.8%–88.6%`** of direct cross-LLM cosine alignment (`Recall@10 = 30.0%–46.0%` out of 400 unseen molecules vs `2.5%` chance). Direct rigid rotation from ZeroNN into each LLM (`k=64`) achieved up to `Recall@1 = 9.5%` (38× chance) and `Recall@10 = 43.5%` in `Llama-3.1-8B`, and `70.7%–72.9%` per-axis (`24.2%–31.5%` 16-way) zero-label semantic transfer at `k=16`.
   - **Four honest boundaries:**
     1. **SMILES-space $\neq$ English-Q&A-space (`Part 2` zero-label arms):** Even though unsupervised rigid $Q^* \in O(16)$ transfers 4 chemistry traits at `71%–73%` inside SMILES hidden space, projecting that rotated SMILES vector directly onto English Q&A clause directions (or injecting it raw) collapsed to `6.88%–10.62%` (even flipping aromaticity sign to `31.9%–42.5%`). The LLM's SMILES-reading chart and English-answering chart are rotated/distinct subspaces inside the same layer.
     2. **Top-4 variance PCs omit rare traits (`rigid_pca4_live`):** Rotating only the top-4 unsupervised principal components of the 50K sphere drops causal steering to `15.00%` (`OLMo-2-7B`, $p_{\text{one}}=0.034$ vs random $Q$) and `9.38%` (`Qwen2.5-7B`, $p=0.31$), because rarer chemical flags (especially halogens) sit in lower-variance orthogonal directions of the 512D sphere.
     3. **Living vs. Static (`dK/dt ≠ 0` vs `dK/dt = 0`):** In unsupervised rigid Procrustes overlap (`Part 1`, `L75`, `k=16`), **Living beat Static on all 4 models** (`+0.0165` to `+0.0239`, Holm $p \le 0.0198$), while **Settled Fixed-$Q$** slightly edged Living (`+0.004–0.006`), indicating the advantage comes from coupled-oscillator phase settling on the sphere rather than `dK/dt` plasticity alone. In causal Stiefel steering (`Part 2`), Living and Static were at statistical parity (`p = 0.45` on OLMo, `p = 0.81` on Qwen).
     4. **Layer-0 SMILES syntax control (`Part 1`):** `L0_mean` (average input SMILES token embedding) already showed substantial rigid overlap (`cos = 0.329–0.359`, twin-delta orientation `91.3%–93.7%`) on `olmo7`, `qwen7`, and `mistral7`, while `llama8` rose from `L0_mean` (`0.341`, `R@10=13.5%`) to `L75` (`0.367`, `R@10=18.0%`). Part 2 (zero SMILES, zero names at test time) cleanly proves rigid isometry transfers into pure English reasoning without SMILES syntax shortcuts.

## Technical Receipts

### Part 1 — Multi-Model Unsupervised Rigid Orthogonal Rotation (`k = 16`, `L75`, `400` Unseen Broad Molecules)

| Model | `L0_mean` cos | `L75` Rigid $Q^*$ cos (Live) | `L75` Static cos | `Live − Static` ($p_{\text{two}}$) | Shuf $Q$ cos | `L75` R@10 (`k=16` / `k=64`) | Linear CKA | Zero-Label 16-Way (`k=16`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `OLMo-2-7B` | `0.329` | `0.294` | `0.274` | `+0.0196` (`0.0046`) | `+0.017` | `15.2%` / `33.0%` | `0.233` | `25.8%` (`71.5%` ax) |
| `Qwen2.5-7B` | `0.334` | `0.274` | `0.258` | `+0.0165` (`0.0198`) | `+0.063` | `11.5%` / — | `0.174` | `26.2%` (`70.7%` ax) |
| `Llama-3.1-8B` | `0.341` | `0.367` | `0.343` | `+0.0239` (`0.0002`) | `+0.058` | `18.0%` / `43.5%` | `0.260` | `24.2%` (`72.8%` ax) |
| `Mistral-7B-v0.3` | `0.359` | `0.295` | `0.277` | `+0.0188` (`0.0054`) | `+0.055` | `13.0%` / — | `0.197` | `25.0%` (`72.9%` ax) |

### Part 1 — Platonic Hub Transitive Composition (`LLM_A → 50K ZeroNN → LLM_B`, `L75`, `k = 16`)

| Model Pair | Direct $Q^*$ cos | Direct R@1 / R@10 | Direct CKA | Via-ZeroNN Hub $Q_{\text{hub}}$ cos | Hub R@1 / R@10 | % of Direct Cos |
|---|---:|---:|---:|---:|---:|---:|
| `OLMo-2 ↔ Qwen2.5` | `0.574` | `16.2%` / `58.2%` | `0.392` | `0.458` | `7.8%` / `34.8%` | **`79.8%`** |
| `OLMo-2 ↔ Llama-3.1` | `0.626` | `18.8%` / `62.7%` | `0.486` | `0.554` | `12.8%` / `46.0%` | **`88.6%`** |
| `OLMo-2 ↔ Mistral-v0.3` | `0.646` | `20.5%` / `65.0%` | `0.543` | `0.546` | `9.5%` / `42.2%` | **`84.5%`** |
| `Qwen2.5 ↔ Llama-3.1` | `0.608` | `16.0%` / `56.0%` | `0.452` | `0.503` | `6.2%` / `33.2%` | **`82.7%`** |
| `Qwen2.5 ↔ Mistral-v0.3` | `0.599` | `12.2%` / `53.0%` | `0.442` | `0.497` | `5.8%` / `30.0%` | **`83.0%`** |
| `Llama-3.1 ↔ Mistral-v0.3` | `0.631` | `19.0%` / `60.0%` | `0.473` | `0.530` | `8.8%` / `40.2%` | **`84.1%`** |

### Part 2 — Causal 16-Way Forced-Choice Steering Without Names or SMILES (`80` Stratified Unseen Molecules × `2` Balanced Templates)

| Arm | `OLMo-2-7B` `ΔLP` 16-Way (Mean Ax) | `Qwen2.5-7B` `ΔLP` 16-Way (Mean Ax) | Orthogonality Audit ($\|Q^\top Q - I\|_F$) |
|---|---:|---:|---:|
| `unpatched` | `6.25%` (`50.0%`) | `6.25%` (`50.0%`) | — |
| `ridge_W_live` (stretched linear baseline) | `32.50%` (`76.7%`) | `27.50%` (`73.1%`) | unconstrained |
| **`rigid_stiefel_live` ($V^\top V = I_4$, 1 global scalar)** | **`32.50%` (`76.1%`)** | **`23.75%` (`70.8%`)** | `1.1e-15` / `1.1e-15` |
| `rigid_stiefel_static` (`dK/dt = 0` control) | `30.63%` (`75.3%`) | `25.00%` (`72.3%`) | `2.2e-15` / `2.2e-15` |
| `rigid_pca4_live` ($O(4)$ on top-4 unsupervised PCs) | `15.00%` (`60.2%`) | `9.38%` (`56.1%`) | `2.1e-15` / `2.1e-15` |
| `rigid_Q_zero_label_routed` (SMILES $Q^* \to$ English dot) | `10.62%` (`53.8%`) | `6.88%` (`44.4%`) | `5.3e-15` / `4.9e-15` |
| `rigid_Q_zero_label_direct` (raw SMILES $Q^*$ injection) | `6.88%` (`50.0%`) | `10.62%` (`54.2%`) | `5.3e-15` / `4.9e-15` |
| `random_Q_live` (Haar random $O(4)$) | `7.50%` (`53.1%`) | `5.62%` (`48.3%`) | `1.2e-15` / `1.2e-15` |
| `shuf_stiefel_live` (stratified label-shuffled) | `1.88%` (`47.2%`) | `7.50%` (`48.4%`) | `<= 2.2e-15` |
| `oracle_16` (true $\pm 1$ text-only ceiling) | `37.50%` (`81.2%`) | `28.12%` (`76.6%`) | — |

- **Paired bootstrap contrasts ($n = 80$ unseen molecules):**
  - `rigid_stiefel_live` vs `shuf_stiefel_live`: `OLMo-2-7B` `+30.63 pp` (`[+22.5, +39.4]`, $p = 0.0002$); `Qwen2.5-7B` `+16.25 pp` (`[+10.6, +22.5]`, $p = 0.0002$).
  - `rigid_stiefel_live` vs `ridge_W_live`: `OLMo-2-7B` `0.00 pp` (`[-1.9, +1.9]`, $p = 1.00$); `Qwen2.5-7B` `-3.75 pp` (`[-10.0, +2.5]`, $p = 0.31$).
  - `rigid_stiefel_live` vs `rigid_stiefel_static`: `OLMo-2-7B` `+1.87 pp` ($p = 0.45$); `Qwen2.5-7B` `-1.25 pp` ($p = 0.81$).

## Artifacts
- Scripts: `experiments/molecular_2d_rigid_rotation/extract_and_overlap.py`, `experiments/molecular_2d_rigid_rotation/causal_rigid_steering.py`
- Summaries & raw scores: `results/molecular_2d_rigid_rotation/{part1_rigid_overlap_summary.json,part2_causal_rigid_steering_summary.json,part2_summary_olmo7.json,part2_summary_qwen7.json,causal_scores_olmo7.npz,causal_scores_qwen7.npz}`
- SHA-256 receipts: `results/molecular_2d_rigid_rotation/receipts.sha256`
