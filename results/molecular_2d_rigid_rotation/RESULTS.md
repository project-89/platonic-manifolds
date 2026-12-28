# M2D-L22: Rigid Orthogonal Rotation ($Q^* \in O(k)$) & Cross-Family Platonic Hub Overlap Into the 50,000-Molecule ZeroNN Sphere

- **Evidence Tier:** `PRELIMINARY / EXPLORATORY`
- **Core Philosophy:** Zero neural-network training on the molecular side. Pure coupled-oscillator geometry (`50,000`-molecule `M2D-L21` ZeroNN sphere on $S^{511}$) tested against frozen pretrained foundation models under orthogonal Procrustes rotations ($Q^* \in O(k)$) and an orthonormal-column molecular readout ($V^\top V = I_4$, all singular values $= 1.000000$, single global calibration RMS scalar).
- **Hardware:** Local Apple M1 Max (`64 GB`, PyTorch `2.15.0` MPS `bfloat16`).
- **Sealed Molecular Inputs:** Reuses the exact `M2D-L21` zero-nonempty-scaffold-overlap splits (`broad_cal=400`, `broad_test=400`, `l20_cal_pairs=300`, `l20_test_pairs=300`; includes `124` acyclic calibration and `115` acyclic test molecules, `23` of which appear in the `80`-molecule Part 2 causal panel, `5` per cell × `2` balanced templates = `160` judgments per model; note the module docstring in `causal_rigid_steering.py` mentions 160 molecules / 10 per cell from an earlier plan, while actual execution used `80` molecules / `5` per cell).
- **Independent Audit:** Cold-start post-run audit by Astra (`gpt-6.3-astra`, `AUDIT_ASTRA.md`) confirmed `0 P0`, byte-for-byte replay of `part1_rigid_overlap_summary.json` (`47c000255808...`), exact replay of all `20` Part 2 arm summaries and `14` paired contrasts, `9/9` SHA-256 receipts PASS, `800/800` RDKit labels & `600/600` twins PASS, zero cross-split leakage, and all `2,486` orthogonal matrices verified $\le 2.17 \times 10^{-14}$. All P1 and P2 reporting precision disclosures from the audit are incorporated below.

## Conceptual Story

1. **What we tested:** Earlier studies (`M2D-L20`/`M2D-L21`) mapped the pure-physics ZeroNN molecular sphere into frozen language models via ridge regression, which can stretch and shear coordinates. Here we tested two tighter geometric questions: (a) under **unsupervised orthogonal Procrustes rotation** ($Q^* \in O(k)$, zero chemistry labels, zero stretching), how much do four independent language-model families (`OLMo-2-7B`, `Qwen2.5-7B`, `Llama-3.1-8B`, `Mistral-7B-v0.3`) overlap with the 50K ZeroNN sphere, with conventional 15D chemical descriptors (`Desc15D`), and with each other transitively through the ZeroNN chart? (b) When steering teacher-forced English candidate log-probabilities on unseen molecules (with **no molecule name and no SMILES string** in the prompt), does replacing unconstrained ridge regression with an **orthonormal-column molecular readout** ($V^\top V = I_4$) and one global calibration RMS scale preserve causal steering?
2. **Outcome:** **Encourageable orthogonal overlap and strong causal score shifts under orthonormal readout — paired with decisive, sobering controls (`Desc15D` wins Part 1 cosine on 4/4 families, `raw_lp` stays near chance, and truly label-free SMILES→English injection does not yet transfer).**
   - **Orthonormal molecular readout preserves causal `ΔLP` shifts (`Part 2`):** Restricting the molecular readout to orthonormal columns ($V^\top V = I_4$, Frobenius error `1.12e-15`) with a single global calibration RMS scalar (followed by `[-1.5, 1.5]` clipping on `39/320` Live, `36/320` Static, and `32/320` PCA4 coordinates, then clause routing over non-orthogonal English directions) produced strong baseline-subtracted 16-way forced-choice shifts without names or SMILES in the evaluation prompt: **`32.50%` vs `32.50%` ridge** ($\Delta = 0.00$ pp `[-1.88, +1.88]`, $p_{\text{two}} = 1.00$; `raw_lp = 10.00%` vs `8.75%` ridge and `9.38%` ground-truth-sign reference `oracle_16`) on `OLMo-2-7B`, and **`23.75%` vs `27.50%` ridge** ($\Delta = -3.75$ pp `[-10.00, +2.50]`, $p_{\text{two}} = 0.31$; `raw_lp = 8.75%` vs `8.13%` ridge and `9.38%` `oracle_16`) on `Qwen2.5-7B`, crushing single-draw shuffled controls (`1.88%` and `7.50%`, both $p_{\text{two}} = 0.0002$). Because no noninferiority margin was pre-registered (and Qwen's CI admits up to a `10 pp` gap), this establishes **no statistically detectable difference under this test** rather than strict equivalence, and demonstrates causal shifts in teacher-forced relative likelihood rather than free-form English reasoning.
   - **Four-family orthogonal hub composition (`Part 1`):** Across all 6 pairs of 4 independent model families, composing orthogonal rotations through the shared 50K ZeroNN PCA chart ($Q_{\text{hub}} = R_A^\top R_B \in O(16)$, max Fro err `8.97e-15`; note that composition uses shared calibration correspondences and does not require test ZeroNN coordinates at inference) retained **`79.8%–88.6%`** of direct cross-LLM cosine (`Recall@10 = 30.0%–46.0%` forward vs `2.5%` chance; reverse `Qwen → OLMo` `R@10 = 30.25%` vs `OLMo → Qwen` `34.75%`). Direct rigid rotation `ZeroNN → LLM` reached `Recall@10 = 26.25%–43.50%` at `k=64` (`R@1 = 6.00%–9.50%`), and `24.25%–26.25%` 16-way (`70.69%–72.88%` mean per-axis) zero-label semantic transfer at `k=16` (`31.5%` in earlier notes was OLMo at `k=64`).
   - **Five honest boundaries & controls:**
     1. **Conventional descriptors (`Desc15D`) beat `Live` cosine on all 4 families (`Part 1`):** `Desc15D` (`k=15`) reached `0.3614` (`OLMo`), `0.4310` (`Qwen`), `0.4490` (`Llama`), and `0.4347` (`Mistral`), significantly beating `Live` (`0.2940 / 0.2741 / 0.3669 / 0.2954`, all Holm-adjusted two-sided $p_{\text{Holm}} = 0.0008$, raw $p \in \{0.0006, 0.0002, 0.0002, 0.0002\}$); Astra verified this advantage persists at matched `k=15` (`0.361–0.449` vs `0.264–0.350`, and `0.503–0.659` with CAL-only standardization). Thus the ZeroNN sphere does not enjoy uniquely privileged broad cosine overlap over standard physicochemical descriptors.
     2. **`L0_mean` SMILES prompt control (`Part 1`):** Averaging input token embeddings across the full non-padding prompt (which includes the fixed suffix `"Chemical properties"`) already yields `cos = 0.329–0.359` and twin-delta orientation `91.3%–93.7%` (twin random sign balance was `136/300` cal, `156/300` test positive — not exact 50/50); only `Llama-3.1-8B` significantly increased broad cosine at `L75` (`0.341 → 0.367`, one-sided Holm $p = 0.0384$), while every family lost twin orientation accuracy at depth (`83.7%–88.3%`).
     3. **Living vs. Settled Fixed-$Q$ vs. Static (`dK/dt ≠ 0` vs `dK/dt = 0`):** In `Part 1` (`L75`, `k=16`), `Live` beat `Static` on all 4 models (`+0.0165` to `+0.0239`, Holm $p_{\text{two}} \le 0.0198$), while `Settled FixedQ` descriptively exceeded `Live` everywhere (`+0.0035` to `+0.0058`), supporting an advantage from spherical anchor settling rather than incremental query-edge plasticity (`dK/dt`). In `Part 2`, `Live` and `Static` Stiefel readouts showed no statistically detectable difference (`p_{\text{two}} = 0.447` OLMo, `0.814` Qwen).
     4. **Unlabeled SMILES→English arms fail to transfer (`Part 2`):** `rigid_Q_zero_label_routed` (no molecular property labels used to fit the bridge) scored `10.62%` (`OLMo`, $p_{\text{two}}=0.575$ vs random $Q$; exploratory $p_{\text{two}}=0.0104$ vs shuffled) and `6.88%` (`Qwen`, $p_{\text{two}}=0.810$ vs random $Q$). `rigid_Q_zero_label_direct` — accurately characterized as an **unlabeled rigid direction with supervised norm matching** because its per-token magnitude matches `delta_ridge_ref` — scored `6.88%` (`OLMo`) and `10.62%` (`Qwen`). Aromaticity was heterogeneous (`46.25% / 39.38%` routed; `31.88% / 42.50%` direct). Whether this reflects rotated SMILES-reading vs. English-answering subspaces remains a **hypothesis**, since decoder, normalization, mechanism, and sample all change between Part 1 and Part 2.
     5. **Top-4 unsupervised PCA subspace (`rigid_pca4_live`, $O(4)$ rotation fitted with calibration labels):** Drops to `15.00%` (`OLMo`, $p_{\text{two}} = 0.0628$ vs random $Q$) and `9.38%` (`Qwen`, $p_{\text{two}} = 0.3095$). Because all 4 traits are balanced (`200/400` each in calibration), trait rarity is not the cause; calibration-only cross-covariance diagnostics show the top-4 global PCs retain only `31.04%` of halogen and `32.97%` of nitrogen squared cross-covariance (vs `57.26%` polarity and `44.21%` aromaticity), supporting the **hypothesis** that leading global variance directions discard nitrogen/halogen variation.

## Technical Receipts

### Part 1 — Multi-Model Unsupervised Rigid Orthogonal Rotation (`k = 16`, `L75`, `400` Unseen Broad Molecules)

| Model | `L0_mean` cos | `L75` Static cos | `L75` Live cos | `L75` Settled-FQ cos | `L75` `Desc15D` (`k=15`) | `Live − Static` (Holm $p_{\text{two}}$) | Shuf $Q$ cos | `L75` R@10 (`k=16` / `k=64`) | Linear CKA | Zero-Label 16-Way (`k=16`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `OLMo-2-7B` | `0.3289` | `0.2744` | `0.2940` | `0.2993` | **`0.3614`** | `+0.0196` (`0.0138`) | `0.0169` | `15.25%` / `33.00%` | `0.2327` | `25.75%` (`71.50%` ax) |
| `Qwen2.5-7B` | `0.3339` | `0.2576` | `0.2741` | `0.2780` | **`0.4310`** | `+0.0165` (`0.0198`) | `0.0632` | `11.50%` / `26.25%` | `0.1740` | `26.25%` (`70.69%` ax) |
| `Llama-3.1-8B` | `0.3406` | `0.3430` | `0.3669` | `0.3726` | **`0.4490`** | `+0.0239` (`0.0008`) | `0.0584` | `18.00%` / `43.50%` | `0.2600` | `24.25%` (`72.81%` ax) |
| `Mistral-7B-v0.3` | `0.3591` | `0.2765` | `0.2954` | `0.2989` | **`0.4347`** | `+0.0188` (`0.0138`) | `0.0550` | `13.00%` / `37.25%` | `0.1972` | `25.00%` (`72.88%` ax) |

*At `k=64`, direct `Recall@1` reaches `6.75%` (`OLMo`), `6.25%` (`Qwen`), `9.50%` (`Llama`), and `6.00%` (`Mistral`) vs `0.25%` chance.*

### Part 1 — Four-Family Platonic Hub Transitive Composition (`LLM_A → 50K ZeroNN → LLM_B`, `L75`, `k = 16`)

| Direction | Direct $Q^*$ cos | Direct R@1 / R@10 | Direct CKA | Via-ZeroNN Hub $Q_{\text{hub}}$ cos | Hub R@1 / R@10 | % of Direct Cos |
|---|---:|---:|---:|---:|---:|---:|
| `OLMo-2 → Qwen2.5` | `0.5737` | `16.25%` / `58.25%` | `0.3917` | `0.4579` | `7.75%` / `34.75%` | **`79.8%`** |
| `OLMo-2 → Llama-3.1` | `0.6255` | `18.75%` / `62.75%` | `0.4864` | `0.5544` | `12.75%` / `46.00%` | **`88.6%`** |
| `OLMo-2 → Mistral-v0.3` | `0.6460` | `20.50%` / `65.00%` | `0.5428` | `0.5460` | `9.50%` / `42.25%` | **`84.5%`** |
| `Qwen2.5 → Llama-3.1` | `0.6081` | `16.00%` / `56.00%` | `0.4517` | `0.5031` | `6.25%` / `33.25%` | **`82.7%`** |
| `Qwen2.5 → Mistral-v0.3` | `0.5993` | `12.25%` / `53.00%` | `0.4420` | `0.4973` | `5.75%` / `30.00%` | **`83.0%`** |
| `Llama-3.1 → Mistral-v0.3` | `0.6306` | `19.00%` / `60.00%` | `0.4731` | `0.5304` | `8.75%` / `40.25%` | **`84.1%`** |

### Part 2 — Causal 16-Way Forced-Choice Shifts Without Names or SMILES (`80` Stratified Unseen Molecules × `2` Balanced Templates)

| Arm | `OLMo-2-7B` `ΔLP` (`raw_lp`, Mean Ax) | `Qwen2.5-7B` `ΔLP` (`raw_lp`, Mean Ax) | Orthogonality Audit ($\|Q^\top Q - I\|_F$, OLMo / Qwen) |
|---|---:|---:|---:|
| `unpatched` *(tied `ΔLP`)* | `6.25%` (`6.25%`, `50.0%`) | `6.25%` (`6.25%`, `50.0%`) | — |
| `ridge_W_live` *(unconstrained linear)* | `32.50%` (`8.75%`, `76.7%`) | `27.50%` (`8.13%`, `73.1%`) | unconstrained |
| **`rigid_stiefel_live`** *(orthonormal $V^\top V = I_4$, 1 RMS + clip)* | **`32.50%`** (`10.00%`, `76.1%`) | **`23.75%`** (`8.75%`, `70.8%`) | `1.12e-15` / `1.12e-15` |
| `rigid_stiefel_static` *(`dK/dt = 0` control)* | `30.63%` (`10.00%`, `75.3%`) | `25.00%` (`9.38%`, `72.3%`) | `2.23e-15` / `2.23e-15` |
| `rigid_pca4_live` *(unsupervised top-4 PCs + supervised $O(4)$)* | `15.00%` (`8.13%`, `60.2%`) | `9.38%` (`5.63%`, `56.1%`) | `2.13e-15` / `2.13e-15` |
| `rigid_Q_zero_label_routed` *(unlabeled bridge → English clause dot)* | `10.63%` (`5.63%`, `53.8%`) | `6.88%` (`5.63%`, `44.4%`) | `5.28e-15` / `4.93e-15` |
| `rigid_Q_zero_label_direct` *(unlabeled rigid dir. + supervised norm match)* | `6.88%` (`6.88%`, `50.0%`) | `10.63%` (`4.38%`, `54.2%`) | `5.28e-15` / `4.93e-15` |
| `random_Q_live` *(single Haar random $O(4)$)* | `7.50%` (`8.75%`, `53.1%`) | `5.63%` (`6.25%`, `48.3%`) | `1.15e-15` / `3.34e-16` |
| `shuf_stiefel_live` *(single trait-balanced shuffle)* | `1.88%` (`5.00%`, `47.2%`) | `7.50%` (`6.88%`, `48.4%`) | `2.10e-15` / `2.00e-15` |
| `oracle_16` *(ground-truth-sign steering reference)* | `37.50%` (`9.38%`, `81.2%`) | `28.13%` (`9.38%`, `76.6%`) | — |

- **Paired bootstrap / sign-flip contrasts ($n = 80$ unseen molecules, 5,000 draws, consistent two-sided $p$):**
  - `rigid_stiefel_live − shuf_stiefel_live`: `OLMo-2-7B` `+30.63 pp [+22.50, +39.38]` ($p_{\text{two}} = 0.0002$); `Qwen2.5-7B` `+16.25 pp [+10.63, +22.50]` ($p_{\text{two}} = 0.0002$).
  - `rigid_stiefel_live − ridge_W_live`: `OLMo-2-7B` `0.00 pp [-1.88, +1.88]` ($p_{\text{two}} = 1.000$); `Qwen2.5-7B` `-3.75 pp [-10.00, +2.50]` ($p_{\text{two}} = 0.310$).
  - `rigid_stiefel_live − rigid_stiefel_static`: `OLMo-2-7B` `+1.88 pp [-1.25, +5.00]` ($p_{\text{two}} = 0.447$); `Qwen2.5-7B` `-1.25 pp [-6.88, +3.75]` ($p_{\text{two}} = 0.814$).
  - `rigid_pca4_live − random_Q_live`: `OLMo-2-7B` `+7.50 pp [+0.63, +14.38]` ($p_{\text{two}} = 0.0628$); `Qwen2.5-7B` `+3.75 pp [-1.88, +10.00]` ($p_{\text{two}} = 0.3095$).
  - `rigid_Q_zero_label_routed − shuf_stiefel_live`: `OLMo-2-7B` `+8.75 pp [+2.50, +15.00]` ($p_{\text{two}} = 0.0104$, exploratory; vs `random_Q`: `+3.13 pp`, $p_{\text{two}} = 0.575$); `Qwen2.5-7B` `-0.63 pp` ($p_{\text{two}} = 1.000$).

## Artifacts & Provenance
- Scripts: `experiments/molecular_2d_rigid_rotation/extract_and_overlap.py`, `experiments/molecular_2d_rigid_rotation/causal_rigid_steering.py`
- Summaries, raw scores & audit: `results/molecular_2d_rigid_rotation/{part1_rigid_overlap_summary.json,part2_causal_rigid_steering_summary.json,part2_summary_olmo7.json,part2_summary_qwen7.json,causal_scores_olmo7.npz,causal_scores_qwen7.npz,AUDIT_ASTRA.md,receipts.sha256}`
- External hidden-state cache digests (local archive, recorded in `AUDIT_ASTRA.md`): `L21 NPZ cd45a524...`, `OLMo f5fdaedb...`, `Qwen 14322f95...`, `Llama 4c7787ed...`, `Mistral f416f41f...`.
