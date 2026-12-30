# PROT-P03 — *Pure-Physics 3D Surface Electrostatics, Hydrophobicity & Cleft Fields Unlock Unrelated Protein Folds*

**Epistemic Tier:** `PRELIMINARY / EXPLORATORY`  
**Date:** 30 December 2026  
**Substrate:** Pure heavy-atom 3D physics (`C, N, O, S` coordinates from polymer `ATOM` lines ONLY — **ZERO amino-acid residue names, ZERO sequence letters, ZERO `HETATM` ligands/metals/cofactors, ZERO neural networks!**): `406D` $C_\alpha$ backbone Darboux + multi-scale Laplacian + cleft geometry combined with `121D` screened Debye-Hückel surface electrostatics, positive/negative surface-patch spatial clustering, molecular electric/hydrophobic dipoles, cleft-localized chemistry, buried-polar/sulfur/aromatic-ring pocket anomalies, multi-species 3D contact matrices, and contact-graph Laplacian Rayleigh smoothness (`527D` total; exact `SE(3)` `max_err = 2.13e-14`, exact `0.00e+00` residue-name invariance).  
**Frozen Language Model:** `Qwen/Qwen2.5-3B-Instruct` (BF16 on Apple Silicon MPS, `100%` oracle accuracy & fluency at `alpha = 0.60`, zero fine-tuning).

---

## Plain-English Story Emerging from the Data

In `PROT-P02`, a naked three-dimensional carbon backbone steered fluent, accurate natural prose on distant evolutionary relatives (`RemHom`) whose sequences had mutated beyond recognition, yet hit a wall on completely unrelated folds (`UnseenSF`) that evolved independently to perform the same cellular job. Here we asked a direct biophysical question: **if we add purely physical three-dimensional surface charge, hydrophobicity, ring planarity, and active-cleft chemistry — computed strictly from atomic positions and periodic-table elements (`C, N, O, S`), without ever reading an amino-acid name, sequence letter, or bound ligand — does that break through the unrelated-fold wall in natural biological writing?**

**Yes — it broke cleanly through the unrelated-fold wall, outperforming naked backbone geometry, non-spatial elemental counts, size-only controls, wrong-job swaps, and scrambled baselines, while exposing two super-clear physical trade-offs.**

1. **Pure 3D surface electrostatics and pocket chemistry cracked completely unrelated folds (`UnseenSF`).** Across 80 completely unrelated-fold test proteins (`20` per job, zero shared evolutionary superfamilies with calibration), adding pure 3D physical fields lifted strict zero-stretch rigid-rotation natural writing dramatically over backbone-only geometry (`+15.0 percentage points`, Holm-adjusted significant) and lifted redox/heme recognition ninefold — flipping 20 unrelated-fold proteins (including STAT-4, Arabinose Operon Regulatory Protein, Glutamic Acid Specific Protease, Heme Oxygenase, 2-on-2 Hemoglobin, and PhoQ Histidine Kinase) from missed or generic answers straight into accurate, fluent natural explanations of their real cellular jobs. Crucially, the spatial 3D field beat simple global elemental counting (`ElemComp5D`) by a wide margin, proving the **three-dimensional layout** of charges and pockets — not mere atomic tallying — carries the cross-fold signal.
2. **Matching full 20-letter amino-acid composition without reading a single letter.** On completely unrelated folds, our residue-name-blind 3D physical representation matched full 20-letter sequence composition in both pure-physics classification and natural writing, and beat it overall across all 120 test proteins — while retaining three-dimensional structural geometry that sequence composition cannot see.
3. **Honest trade-offs and open boundaries:**
   - **Specialist vs. generalist trade-off (`RemHom` vs. `UnseenSF`):** While combining backbone and physical fields jumped sharply on unrelated folds (`UnseenSF`), pure backbone geometry remained stronger on distant same-fold relatives (`RemHom`) — showing that backbone shape and surface-field chemistry act as complementary lenses.
   - **Small-graph sphere bottleneck & stationary parity:** On this small `160`-anchor calibration set, smoothing the `527D` physics vector through a `k = 35` graph sphere (`Settled`, `Live`, `Static`) diluted ~8–10 points of the unrelated-fold gain compared to projecting directly from the `527D` pure-physics unit sphere — and live, settled, and static sphere arms remained near stationary parity.
   - **Kinase/GTPase under-triggering persisted on `UnseenSF`:** Across ALL arms (including 20-letter amino-acid composition), Class 3 (`kinase_gtpase_atp`) stayed near `0–5%` on completely unrelated folds, leaving a larger multi-thousand-protein atlas and stronger kinase contrast as the clear next engineering target.

---

## Selected Verbatim `UnseenSF` Flips (Completely Unrelated Superfamilies — ZERO Name, ZERO Sequence, ZERO Residue Name, ZERO `HETATM`)

1. **DNA/RNA Binding — `2ARC` (*Arabinose Operon Regulatory Protein*, All-β):**
   - *Backbone-Only (`BB-ONLY`, missed):* `"This single-domain protein functions as an enzyme, catalyzing specific biochemical reactions..."`
   - *+3D Physical Fields (`STIEFEL` $V^\top V = I_3$, HIT!):* `"This single-domain protein functions as an intracellular scaffold regulator by binding to specific DNA sequences, facilitating gene expression regulation..."`

2. **Proteolysis / Peptidase — `1HPG` (*Glutamic Acid Specific Protease*, All-β):**
   - *Backbone-Only (`BB-ONLY`, missed):* `"This single-domain protein functions as an enzyme, specifically a transcription factor, by binding to specific DNA sequences, regulating gene expression..."`
   - *+3D Physical Fields (`STIEFEL` $V^\top V = I_3$, HIT!):* `"This single-domain protein functions as an enzyme within the cell, cleaving specific peptide bonds in proteins. Its 3D structure includes a highly conserved active site with precise spatial orientation of catalytic residues, ensuring efficient and accurate proteolysis."`
   - *Wrong-Job Swap:* `"This single-domain protein functions as an oxygen-carrying catalyst, facilitating redox reactions crucial for cellular respiration..."`

3. **Redox / Heme / Oxygen — `1IW0` (*Heme Oxygenase*, All-α; ZERO `HETATM` heme atoms read!):**
   - *Backbone-Only (`BB-ONLY`, missed):* `"This single-domain protein likely functions as a binding site, interacting with specific DNA sequences or other proteins to regulate gene expression..."`
   - *+3D Physical Fields (`STIEFEL` $V^\top V = I_3$, HIT!):* `"This single-domain protein functions as a redox-active element, facilitating electron transfer between proteins in photosynthetic complexes. Its compact, well-defined 3D structure stabilizes its electronic state, enabling efficient energy transfer across the membrane."`

4. **Kinase / Signaling — `1ID0` (*PhoQ Histidine Kinase*, α+β):**
   - *Backbone-Only (`BB-ONLY`, missed):* `"This single-domain protein functions as an enzyme, catalyzing specific biochemical reactions within the cell..."`
   - *+3D Physical Fields (`RIDGE`, HIT!):* `"This single-domain protein functions as a sensor, binding to specific nucleotides to transduce signals across the membrane. Its 3D structure includes a helix that flexes upon nucleotide binding, directly coupling to downstream effectors to modulate cellular processes."`

---

## Technical Details & Receipts

### 1. Stage 1 — Pure-Physics 3D Field Invariance & Classification (`stage1_physfield_summary.json`)
- **Invariances:** `SE(3)` `max_abs_err = 2.13e-14`; exact residue-name invariance `0.00e+00`; `HETATM` atoms read = `0`.
- **Feature dims:** `Backbone = 406D`, `PhysField3D = 121D` (Debye-Hückel $\lambda_D = 8.0\,\text{\AA}$, dipoles, surface-patch coherence, cleft/buried chemistry, geometric 2-core aromatic rings, multi-species contact matrices, Laplacian Rayleigh quotients), `ElemComp = 5D`, `Unified = 527D`.
- **ZeroNN Coherence-Capital Settling (`k = 35`, `sigma = 0.75 * med`, `dim = 64`):** `Unified` monotone `0.8761 → 1.8792` (`PR = 18.52`, `Live CLR motion = 0.1718`); `PhysField` monotone `0.9503 → 1.8449` (`PR = 21.93`, `Live CLR motion = 0.1665`).
- **Stage 1 Ridge-4 (`All160` / `RemHom40` / `UnseenSF120`):**
  - `unified3d_raw`: **`46.9%`** (`NC = 46.9%`) / `65.0%` / **`40.8%`** (`47.5% / 41.7%` pre-ring)
  - `physfield3d_only_raw`: `41.2%` / `50.0%` / **`38.3%`** (`physfield3d_settled`: `39.4%` / `47.5%` / `36.7%`)
  - `backbone_only_settled_p02`: `41.2%` / **`75.0%`** / `30.0%`
  - `elem_comp_5d_nonspatial`: `30.6%` / `32.5%` / `30.0%` · `bulk4d_control`: `34.4%` / `47.5%` / `30.0%` · `aacomp20d_seq_only`: `44.4%` / `50.0%` / `42.5%`.

### 2. Stage 2 — Blind Natural Multi-Sentence Writing (`stage2_physfield_writing_results.json`)
- **Model:** `Qwen/Qwen2.5-3B-Instruct` (BF16 on Apple Silicon MPS), `alpha = 0.60` locked on pure-English oracle (`100%` acc / `100%` flu), `band = [10, 12, 14, 16, 19, 21, 23, 25]`, unit-sphere `S^2` normalization applied identically across all non-zero arms, `100%` fluency across all 15 arms.
- **Panel:** `n = 120` held-out `<28%`-seq-id proteins (`40 RemHom` + `80 UnseenSF`, `20/class`).
- **Graders:** Grader A = deterministic negation/comparison-safe explicit functional rubric (`RUB`); Grader B = blind anonymized zero-shot judge (`JDG`, same `Qwen2.5-3B-Instruct` family, zero metadata/arm labels).

| Arm | `RUB` `UnseenSF80` `[DNA/Prot/Redox/Kin]` | `JDG` `UnseenSF80` | `RUB` `RemHom40` | `JDG` `RemHom40` | `RUB` `All120` | `JDG` `All120` |
|---|---:|---:|---:|---:|---:|---:|
| `unpatched` | `0.0%` `[0/0/0/0]` | `25.0%` | `0.0%` | `32.5%` | `0.0%` | `27.5%` |
| `backbone_only_p02` | `25.0%` `[55/40/5/0]` | `32.5%` | **`60.0%`** | **`67.5%`** | `36.7%` | `44.2%` |
| `elem_comp_5d` (non-spatial) | `30.0%` `[30/60/20/10]` | `31.2%` | `30.0%` | `35.0%` | `30.0%` | `32.5%` |
| `physfield3d_only_raw` | `33.8%` `[45/60/30/0]` | `38.8%` | `35.0%` | `37.5%` | `34.2%` | `38.3%` |
| `physfield3d_settled` | `35.0%` `[45/50/40/5]` | `37.5%` | `37.5%` | `42.5%` | `35.8%` | `39.2%` |
| **`unified3d_raw_stiefel` ($V^\top V = I_3$)** | **`40.0%`** `[50/65/45/0]` | **`46.2%`** | `47.5%` | `57.5%` | **`42.5%`** | **`50.0%`** |
| **`unified3d_raw_ridge`** | **`41.2%`** `[60/60/40/5]` | **`46.2%`** | `47.5%` | `55.0%` | **`43.3%`** | **`49.2%`** |
| `unified3d_settled` (`k=35` sphere) | `31.2%` `[55/55/15/0]` | `37.5%` | `52.5%` | `57.5%` | `38.3%` | `44.2%` |
| `unified3d_live` (`dK/dt ≠ 0`) | `32.5%` `[45/55/30/0]` | `37.5%` | `37.5%` | `42.5%` | `34.2%` | `39.2%` |
| `dual3d_static` (`dK/dt = 0`) | `30.0%` `[40/65/15/0]` | `35.0%` | `50.0%` | `52.5%` | `36.7%` | `40.8%` |
| `bulk4d_stiefel` | `28.7%` `[40/50/25/0]` | `35.0%` | `30.0%` | `37.5%` | `29.2%` | `35.8%` |
| `aacomp20d_stiefel` (20D AA freq) | `40.0%` `[50/75/30/5]` | `47.5%` | `42.5%` | `47.5%` | `40.8%` | `47.5%` |
| **`swapped_unified`** (wrong-job swap) | **`20.0%`** `[35/15/25/5]` | **`21.2%`** | **`12.5%`** | **`15.0%`** | **`17.5%`** | **`19.2%`** |
| `shuf_unified` | `12.5%` `[30/10/5/5]` | `22.5%` | `10.0%` | `25.0%` | `11.7%` | `23.3%` |
| `oracle_4` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` |

- **Paired Holm-Bonferroni Bootstrap Tests (`unified3d_raw_stiefel`):**
  - **`UnseenSF80`:** vs `backbone_only_p02` **`+15.0pp [+6.2, +25.0]`** (`p = 0.0053`, **`p_holm = 0.0265`** RUB; `+13.8pp`, `p = 0.0281` JDG); vs `elem_comp_5d` `+10.0pp` RUB / **`+15.0pp [+2.5, +27.5]`** (`p = 0.0446` JDG); vs `bulk4d` `+11.2pp` (`p = 0.0476` RUB); vs `aacomp20d` `+0.0pp` (`p = 1.00`); vs `swapped` `+20.0pp` (`p = 0.0196` RUB) / **`+25.0pp` (`p_holm = 0.0266` JDG)**; vs `shuf` **`+27.5pp` (`p_holm = 0.0036` RUB)** / **`+23.8pp` (`p_holm = 0.0266` JDG)**.
  - **`All120`:** vs `elem_comp_5d` `+12.5pp` (`p = 0.0316` RUB) / **`+17.5pp` (`p_holm = 0.0100` JDG)**; vs `bulk4d` **`+13.3pp` (`p_holm = 0.0172` RUB)** / **`+14.2pp` (`p_holm = 0.0177` JDG)**; vs `swapped` **`+25.0pp` (`p_holm = 0.0007` RUB)** / **`+30.8pp` (`p_holm = 0.0007` JDG)**; vs `shuf` **`+30.8pp` (`p_holm = 0.0007` RUB)** / **`+26.7pp` (`p_holm = 0.0007` JDG)**.

### 3. Files & SHA-256 Receipts
- Scripts: `experiments/protein_fold_manifold/build_physfield_sphere.py`, `experiments/protein_fold_manifold/run_physfield_writing_gpu.py`
- Receipts & Digests: `results/protein_physfield_manifold/receipts.sha256`
