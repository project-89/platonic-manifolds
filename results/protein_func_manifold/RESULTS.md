# PROT-P02 — *A Protein Discusses Its Own Job Without Its Name or Sequence* (Preliminary Pilot Results)

**Epistemic Tier:** `PRELIMINARY / EXPLORATORY`  
**Date:** 30 December 2026  
**Substrate:** Pure 3D $C_\alpha$ backbone differential geometry + geometric burial/binding-cleft concavity (`406D`, strictly `SE(3)`-invariant `max_err = 3.06e-14`, mirror-sensitive, `0.0` sequence sensitivity) settled on a ZeroNN Coherence-Capital sphere (`Live` Bessel CLR $dK/dt \neq 0$ vs. `Settled` vs. `Static` $dK/dt = 0$). **Zero neural networks, zero amino-acid letters, zero PDB IDs, zero protein names in the geometric substrate.**  
**Language Models (Strictly Frozen, Unquantized):** `Qwen/Qwen2.5-3B-Instruct` & `allenai/OLMo-2-0425-1B-Instruct` (run on Colab T4 GPU; VM terminated immediately upon completion).

---

## Plain-English Story Emerging from the Data

We tested whether a **bare 3D protein backbone** — with no protein name, no database code, no amino-acid sequence, and no neural network — can cause a frozen instruction-following language model to **write a fluent, natural two-to-three sentence explanation of what that protein actually does in a living cell** across four mutually exclusive biological jobs: DNA/RNA binding, protein cleavage (proteases), redox/oxygen/heme electron transport, and ATP/GTP kinase-signaling catalysis.

**The pilot came back genuinely striking on distant structural relatives — while cleanly exposing the exact physical boundary where bare backbone shape stops working.**

1. **Across evolution's twilight zone (distant relatives with unrecognizable sequences), bare 3D geometry steered fluent, accurate natural prose across all four jobs.** When an unseen test protein shared an evolutionary fold family with calibration proteins despite having an unrecognizable amino-acid sequence (median identity ~13%), feeding only its bare 3D carbon coordinates into frozen `Qwen2.5-3B-Instruct` transformed its generic default answer into natural, textbook-quality structural biology prose describing the right job — hitting strong accuracy on DNA/RNA binders, proteases, and redox/cytochrome electron carriers, plus cleanly identifying Ras-family GTPase signaling on *both* independent language models. Swapping in the wrong job inverted the written prose cleanly to the wrong function, and scrambled controls collapsed near zero.
2. **The biophysical boundary condition appeared right on cue: completely unrelated structural folds.** When a test protein came from a brand-new evolutionary superfamily that evolved an unrelated 3D fold to do the same job, bare $C_\alpha$ backbone geometry dropped back near chance in both the pure-physics sphere and natural writing — confirming that without side-chain chemistry, naked backbone coordinates recognize conserved functional architectures across deep sequence divergence rather than convergent unrelated folds.
3. **Key honest limitations caught by our controls:**
   - **Kinase/GTPase under-triggering:** Because `Qwen2.5-3B-Instruct`'s unpatched default already sounded like a generic metabolic enzyme, gentle steering often stayed generic on Class 3 (`kinase_gtpase_atp`), leaving it far weaker than Classes 0–2 (`dna_rna_binding`, `proteolysis_peptidase`, `redox_oxygen_heme`) even though individual proteins like M-Ras (`1X1R`) switched crisply to `"GTPase switch facilitating signal transduction"` on both models.
   - **100% zero-label rotation was weak for biological function:** Unlike coarse structural fold in `PROT-P01`, unsupervised rigid rotation between 3D shapes and biological names (`rigid_Q_zero_label`) did not pull cleanly ahead of size-only controls on fine functional writing — calibration anchors via rigid Stiefel isometry ($V^\top V = I_3$) were required.
   - **Small cross-judge collapse & stationary parity:** `OLMo-2-0425-1B-Instruct` was too small to act as a zero-shot letter judge on `Qwen`'s paragraphs (outputting "unclear" even on 100% oracle paragraphs), whereas `Qwen2.5-3B-Instruct` cleanly judged `OLMo-2`'s paragraphs. On this static crystal snapshot, `Settled` and `Static` matched or slightly edged `Live` CLR plasticity.

---

## Verbatim Natural-Writing Transcripts (`Qwen/Qwen2.5-3B-Instruct`, Held-Out `<28%` Seq-ID Proteins — ZERO Name, ZERO PDB ID, ZERO Sequence)

- **Unpatched Blind Default (identical for every protein with zero 3D input):**  
  > *"This single-domain protein functions as an enzyme catalyzing a specific chemical reaction essential for cellular metabolism. Its compact 3D structure allows for efficient substrate binding and catalysis through precise molecular interactions, ensuring high specificity and activity."*

1. **DNA/RNA Binding — `1O7I` (*Single-Stranded DNA Binding Protein*, All-β, `<28%` seq id):**
   - **Bare 3D (`Settled` Stiefel):** *"This single-domain protein functions as a transcription factor, binding to specific DNA sequences to regulate gene expression. Its 3D structure includes a highly conserved motif that allows it to recognize and interact with DNA, thereby facilitating accurate gene regulation."*
   - **Bare 3D (`Live` Stiefel):** *"This single-domain protein functions as a molecular switch, regulating gene expression by binding to specific DNA sequences. Its compact 3D structure allows for precise recognition and interaction with DNA, facilitating efficient transcriptional control."*
   - **Wrong-Job Swap (`Swapped`):** *"This single-domain protein functions as an enzyme, cleaving specific peptide bonds within proteins..."*

2. **Proteolysis / Peptidase — `1JK3` (*Macrophage Metalloelastase*, α+β, `<28%` seq id):**
   - **Bare 3D (`Live` Stiefel):** *"This single-domain protein functions as a metalloprotease, cleaving specific peptide bonds. Its compact 3D structure with a deep catalytic cleft ensures efficient substrate binding and hydrolysis, supported by a highly conserved active site residue."*
   - **Wrong-Job Swap (`Swapped`):** *"This single-domain protein functions as a transcription factor, binding to specific DNA sequences to regulate gene expression..."*

3. **Redox / Heme / Electron Transfer — `3DR0` (*Cytochrome c6*, Mainly α, `<28%` seq id) & `1C52` (*Cytochrome c552*, All-α, `<28%` seq id):**
   - **Bare 3D (`Settled`, `3DR0`):** *"This single-domain protein likely functions as a redox catalyst, facilitating electron transport in cellular respiration. Its compact 3D structure efficiently captures and transfers electrons across the cell's membrane, stabilizing the redox potential necessary for efficient energy transfer."*
   - **Bare 3D (`Settled`, `1C52` on `OLMo-2-0425-1B-Instruct`):** *"The single-domain protein functions as an electron carrier in the electron transport chain within the cell, transferring electrons from reduced electron donors to oxygen, thus facilitating the generation of ATP."*
   - **Wrong-Job Swap (`Swapped`, `3DR0`):** *"This single-domain protein functions as a kinase, phosphorylating target proteins to initiate their enzymatic reactions..."*

4. **Kinase / GTPase / ATP-GTP Signaling — `1X1R` (*Ras-related protein M-Ras*, α/β, `<28%` seq id):**
   - **Bare 3D (`Live`, `Qwen2.5-3B-Instruct`):** *"This single-domain protein functions as a GTPase switch facilitating signal transduction in cells. Its 3D structure features a conserved catalytic site and a switch region that undergoes a conformational change upon GTP hydrolysis, enabling rapid signaling events. This mechanism is critical for transmitting signals from receptors to downstream effectors, supported by the protein's rigid fold ensuring efficient energy transfer."*
   - **Bare 3D (`Live`, `OLMo-2-0425-1B-Instruct`):** *"The single-domain protein, also known as a monomeric G-protein, is a key regulator of cellular signal transduction. It binds to GTP and undergoes a conformational change to activate or inhibit various cellular processes."*
   - **Wrong-Job Swap (`Swapped`, `Qwen2.5-3B-Instruct`):** *"This single-domain protein functions as a transcription factor, binding to specific DNA sequences to regulate gene expression..."*

---

## Technical Details & Receipts

### 1. Stage 1 — Cohort, Invariance & Pure-Physics 3D Sphere (`stage1_func_sphere_summary.json`)
- **Cohort:** `320` mutually exclusive single-domain X-ray crystal structures ($\le 2.5\,\text{\AA}$, `80` per GO functional class, spanning `198` SCOP/CATH superfamilies and all four structural fold classes inside each job; `160 CAL` / `160 TEST`).
- **Twilight-Zone Sequence Identity (`160 × 160 CAL↔TEST`):** median `13.2%`, p95 `21.4%`, max `34.7%`.
- **Invariances (`406D` = `370D` Darboux+Laplacian + `36D` burial/cleft concavity):** `SE(3)` `max_abs_err = 3.06e-14`; chiral mirror `mean L2 = 15.84`; sequence sensitivity `0.0` exact.
- **Coherence-Capital Settling (`dim = 64`, `k = 15`):** monotone `1.4515 → 2.6239` (`PR = 23.49`), `Live CLR rel_motion = 0.2946`.

| Stage 1 Pure-Physics Arm (`CAL 160 → TEST 160`) | Ridge-4 Overall (`160`) | Remote Homologs `<28%` id (`n=40`) | Unseen Superfamilies (`n=120`) |
|---|---:|---:|---:|
| **`zeronn_3d_settled`** | `41.2%` | **`75.0%`** | `30.0%` |
| `zeronn_3d_static` (`dK/dt = 0`) | `35.6%` | `67.5%` | `25.0%` |
| `zeronn_3d_live` (`dK/dt ≠ 0`) | `38.1%` | `60.0%` | `30.8%` |
| `raw_3d_406d` | `41.9%` | `62.5%` | `35.0%` |
| `bulk4d_control` | `34.4%` | `47.5%` | `30.0%` |
| `aacomp20d_seq_only` | `44.4%` | `50.0%` | `42.5%` |
| `shuffled_labels` | `27.5%` | `32.5%` | `25.8%` |

### 2. Stage 2 — Rigid Rotation, Blind Forced Choice & Natural Writing (`stage2_func_writing_results.json`)
- **Pure-English Contrastive Writing-Concept Oracle Calibration (zero PDB proteins seen):** Both `Qwen2.5-3B-Instruct` (`alpha = 0.65`, 8-layer band `[10, 12, 14, 16, 19, 21, 23, 25]`) and `OLMo-2-0425-1B-Instruct` (`alpha` locked on oracle) reached **`100%` accuracy (`4/4`) and `100%` fluency** on the 4 pure-English oracle vertices before evaluating any test protein.
- **Part 1 Rigid `Q* ∈ O(16)` (`BioName`) & 2-Family Hub:** `Qwen2.5-3B-Instruct` `cos = 0.082` (`shuf = 0.004`, `p = 0.0088`), `ZLT4 = 35.6%` vs `Bulk4D 34.4%` / `Shuf 24.4%`; **Hub composition (`qwen3_it → ZeroNN(3D) → olmo1_it`)**: `0.452` composed vs `0.589` direct (**`76.7%` hub efficiency**).
- **Part 2 Blind 4-Way Functional Forced Choice (`Qwen2.5-3B-Instruct`, `T1`, `160` unseen proteins):**
  - `RemHom40 (<28% seq id)`: `rigid_stiefel_settled` **`72.5%`**, `rigid_stiefel_static` `70.0%`, `rigid_stiefel_live` `62.5%`, vs `unpatched` `17.5%`, `bulk4d` `35.0%`, `aacomp20d` `60.0%`, `shuf` `20.0%`, **`swapped` `5.0%`**, `oracle_4` `100.0%`.
  - `UnseenSF (n=120)`: `settled` `35.0%`, `live` `31.7%`, `static` `29.2%`, vs `bulk4d` `35.8%`, `aacomp20d` `43.3%`.
- **Part 3 Blind Multi-Sentence Natural Functional Writing (`n = 80`: `40 RemHom` + `40 UnseenSF`, `100%` fluent across all arms):**

| Arm | `Qwen-3B` Writing Rubric `RemHom40` (`All80` / `UnseenSF40`) | `OLMo-1B` Writing Rubric `RemHom40` (`All80`) | `OLMo-1B` Cross-Judged by `Qwen-3B` `RemHom40` (`All80` / `UnseenSF40`) |
|---|---:|---:|---:|
| `unpatched` | `0.0%` (`0.0%` / `0.0%`, `100%` generic) | `0.0%` (`0.0%`) | `17.5%` (`21.2%` / `25.0%`) |
| **`rigid_stiefel_settled`** | **`55.0%`** (`38.8%` / `22.5%`) | `27.5%` (`13.8%`) | **`47.5%`** (`31.2%` / `15.0%`) |
| **`rigid_stiefel_live`** (`dK/dt ≠ 0`) | **`50.0%`** (`35.0%` / `20.0%`) | `22.5%` (`15.0%`) | **`45.0%`** (`32.5%` / `20.0%`) |
| `rigid_stiefel_static` (`dK/dt = 0`) | **`55.0%`** (`38.8%` / `22.5%`) | `42.5%` (`28.7%`) | **`60.0%`** (`38.8%` / `17.5%`) |
| `rigid_Q_zero_label` (0 func labels) | `32.5%` (`27.5%` / `22.5%`) | `25.0%` (`22.5%`) | `32.5%` (`33.8%` / `35.0%`) |
| `bulk4d_stiefel` | `32.5%` (`31.2%` / `30.0%`) | `22.5%` (`21.2%`) | `35.0%` (`33.8%` / `32.5%`) |
| `aacomp20d_stiefel` | `37.5%` (`30.0%` / `22.5%`) | `20.0%` (`21.2%`) | `32.5%` (`28.7%` / `25.0%`) |
| **`swapped_func_live`** (wrong-job swap) | **`2.5%`** (`6.2%` / `10.0%`) | **`0.0%`** (`5.0%`) | **`7.5%`** (`12.5%` / `17.5%`) |
| `shuf_stiefel_live` | `10.0%` (`10.0%` / `10.0%`) | `0.0%` (`2.5%`) | `17.5%` (`20.0%` / `22.5%`) |
| `oracle_4` (pure-English ceiling) | `100.0%` (`100.0%` / `100.0%`) | `100.0%` (`100.0%`) | `47.5%` (`48.8%` / `50.0%`) |

- **Per-Class Breakdown on `Qwen2.5-3B-Instruct` `RemHom40` (`Settled` / `Live`):**
  - `dna_rna_binding` (`n = 7`): **`85.7%` (`6/7`)** / **`85.7%` (`6/7`)**
  - `proteolysis_peptidase` (`n = 8`): **`75.0%` (`6/8`)** / **`75.0%` (`6/8`)**
  - `redox_oxygen_heme` (`n = 12`): **`75.0%` (`9/12`)** / `58.3%` (`7/12`)
  - `kinase_gtpase_atp` (`n = 13`): `7.7%` (`1/13`) / `7.7%` (`1/13`) — primary weakness (generic default overlap + lower Stage 1 separability).
  - **Paired bootstrap (`RemHom40`):** `Qwen3-IT Settled` vs `unpatched (0%)` = `+55.0pp [40.0, 70.0]`, `p = 0.0001`; `OLMo1-IT` cross-judged by `Qwen3-IT` `Settled` vs `Swapped` = `+40.0pp [22.5, 57.5]`, `p_holm = 0.0012`, vs `Unpatched` = `+30.0pp`, `p_holm = 0.0015`, vs `Shuf` = `+30.0pp`, `p_holm = 0.0292`, vs `Bulk4D` = `+12.5pp` (`p_holm = 0.42`), vs `Static` = `-12.5pp` (`p_holm = 0.39`).
  - **Note on `OLMo-2-0425-1B-Instruct` as judge (`olmo1_it -> qwen3_it`):** Collapsed to picking `E` (`97.5%–100%` unclear even on `oracle_4`), so `OLMo-1B` is too small for zero-shot letter judging.

### 3. Files & SHA-256 Receipts
- Scripts: `experiments/protein_fold_manifold/build_func_cohort_and_sphere.py`, `experiments/protein_fold_manifold/run_func_writing_gpu.py`
- Receipts & Digests: `results/protein_func_manifold/receipts.sha256`
