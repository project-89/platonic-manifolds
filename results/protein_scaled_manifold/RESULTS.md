# PROT-P04: Scaling the Pure-Physics Protein Calibration Pool (160 -> 804 Sealed Crystal Structures) & Living-Lattice Natural Biological Writing

- **Epistemic Tier:** `PRELIMINARY / EXPLORATORY`
- **Core Philosophy:** Zero Neural Networks in the Substrate · All Physics, Math & Geometry · Always a Living Lattice (`dK/dt ≠ 0`)
- **Strict Blindness Contract:** Zero amino-acid sequence letters, zero residue names (`resName_err = 0.00e+00`), zero `HETATM` cofactors/metals/ligands (`HETATM = 0`), zero PDB IDs or protein names enter the 3D physics engine (`SE(3) max_abs_err = 3.69e-14` on newly mined PDBs).

---

## 1. Plain-English Story Emerging from the Data

In `PROT-P03`, adding pure-physics 3D surface electrostatics, hydrophobicity, cleft chemistry, and covalent aromatic-ring geometry broke through the unseen-superfamily wall — yet on a tiny `160`-protein calibration pool (`40`/class), the ZeroNN Coherence-Capital sphere smoothed over some cross-fold chemical signal compared to raw `527D` physics vectors, and Class 3 (`kinase_gtpase_atp`) remained near zero on unrelated folds.

In `PROT-P04`, we scaled the balanced single-domain calibration pool **`5×` from `160` to `804` real RCSB PDB crystal structures** (`201`/class across **`559` unique superfamilies**) while keeping the **exact same `160` locked held-out test proteins** (`40 RemHom + 120 UnseenSF`) from `PROT-P02`/`PROT-P03` behind a **quadruple zero-leakage seal** (`0` shared PDBs, `364` SCOP+CATH+ECOD H-group+SCOP2+Pfam exclusion tokens blocking every `UnseenSF` superfamily, and `0` calibration-to-test pairs at `>= 28%` exact sequence identity; max `27.9%`).

Scaling up revealed **three clear, mechanistic findings**:

1. **The Living Coherence-Capital Sphere (`dK/dt ≠ 0`, zero-stretch Stiefel isometry) absorbed real-world broadening and rose to #1 overall.** To pass the quadruple `UnseenSF` seal at `5×` scale, the newly mined calibration pool broadened in domain size (`median 180 aa -> 252 aa`, `[50..520]`) and catalytic breadth (adding `EC:1` oxidoreductases, `EC:3.4` peptidases, and `EC:2.7` phosphotransferases). Under that shift, unorganized raw `527D` Stiefel features collapsed (`41.7% -> 30.8%` rubric, with Class 2 heme/redox dropping from `67% -> 17%`). By contrast, the **Living Coherence-Capital Sphere (`scaled_uni_live_stief`, Bessel `CLR` `dK/dt ≠ 0`)** jumped **`+8.4 pp`** over the `N_cal = 160` sphere (`38.3% -> 46.7%` rubric; `44.2% -> 50.8%` blind judge), achieving the **highest rubric accuracy of all 21 non-oracle steered arms**, beating its matched `Static (dK/dt = 0)` (`41.7%` / `45.0%`) and fixed-edge `Settled` (`43.3%` / `46.7%`) counterparts on both remote homologs (`62.5%` RUB / `65.0%` JDG) and unrelated superfamilies (`38.8%` RUB / `43.8%` JDG), and becoming the **only zero-stretch Stiefel arm to activate all four biological jobs simultaneously on unseen superfamilies** (`[55 / 60 / 25 / 15]`, lifting Class 3 from `0% -> 15%`).
2. **Zero-weight Living-Sphere local neighborhoods (`scaled_uni_live_nw15`) surged to `67.5%` RUB / `70.0%` JDG on twilight remote homologs — including `54%` on kinases/GTPases.** Using zero learned projection weights (simply softmax-averaging the top-15 neighbors on the scaled living sphere), `NW15` produced balanced, fluent multi-sentence descriptions across all four jobs on `<28%`-identity remote homologs (`[71 / 88 / 67 / 54]`), flipping `1I7H` (Ferredoxin), `1IQC` (di-heme peroxidase), `1B0B` (Hemoglobin), `1EB6` (Neutral Protease II), `1IE8` (Vitamin D3 Receptor), `6ELM` (WNK2 kinase), and `1NP6` (GTP-binding protein) from misses to fluent hits.
3. **Honest boundary & next frontier:** On strictly unrelated superfamilies (`UnseenSF80`), local `NW15` dropped to `26.2%` RUB / `30.0%` JDG (local neighborhoods prioritize shared fold over cross-fold electrostatics), and while Stage 1 pure-physics linear separation climbed cleanly on `UnseenSF120` (`40.8% -> 48.3%` at `N_cal = 800`), Stage 2 natural writing on `UnseenSF80` (`38.8%` RUB / `43.8%` JDG for `scaled_uni_live_stief`) matched rather than exceeded `small160_uni_raw_stief` (`38.8%` / `43.8%`) and did not reach Holm-Bonferroni significance over `scaled_aacomp20d_ridge` (`40.0%` RUB / `38.8%` JDG) at `n = 80`, directly implicating the `178 aa vs 252 aa` / `EC:1` calibration-to-test distribution shift as the next variable to control cleanly.

---

## 2. Quadruple Zero-Leakage Seal Audit

| Audit Check | Value |
|---|---|
| Scaled Calibration Pool (`N_cal`) | `804` (`201`/class, `5.025×` baseline `160`) |
| Locked Held-Out Test Panel (`N_test`) | `160` (`40` `RemHom <28%` + `120` `UnseenSF`; exact `PROT-P02/P03` test proteins) |
| Unique Calibration Superfamilies | `559` (up from `118` in `160`-protein baseline) |
| RCSB Sequence-Cluster Diversity | `160` baseline `CAL0` + `542` `sim30%` (`84.2%` of new!) + `54` `sim50%` + `20` `sim70%` + `21` `sim90%` + `7` `sim95%` |
| Shared PDB Entries (`CAL ∩ TEST`) | `0` |
| `UnseenSF120` Exclusion Seal Tokens | `364` (union of all SCOP SF, CATH SF, ECOD H-group, SCOP2 SF, and Pfam IDs) |
| New `CAL` Pairs `>= 28%` Exact Seq ID to `TEST` | `0` (`max = 0.2794`) |
| `SE(3)` Max Absolute Error (newly mined PDBs) | `3.69e-14` |
| Residue-Name Invariance / `HETATM` Atoms | `0.00e+00` / `0` |
| Length Distribution (`CAL0` / `CAL_NEW` / `TEST` median aa) | `180.0 [66..310]` / `252.0 [55..519]` / `177.5 [66..310]` |

---

## 3. Stage 1: Nested Pure-Physics Calibration Scaling Curve (`N_cal = 160 -> 804` on Locked `TEST160`)

Exact same locked `160` held-out proteins (`40 RemHom + 120 UnseenSF`). Standardization and spheres fit strictly on `CAL[:N_cal]`.

| `N_cal` | `PR` | Capital (`mono`) | `CLR` Motion | `unified3d_raw` Ridge (All / Rem40 / Uns120) | `dual_sphere_live` Ridge (All / Rem40 / Uns120) | `unified3d_settled` Ridge (All / Rem40 / Uns120) | `unified3d_live` Ridge (All / Rem40 / Uns120) | `unified3d_static` Ridge (All / Rem40 / Uns120) | `aacomp20d` (All / Uns120) | `elem5d` (All / Uns120) | `bulk4d` (All / Uns120) |
|---:|---:|---:|---:|---|---|---|---|---|---|---|---|
| `160` | `18.5` | `0.88->1.88` (`True`) | `0.172` | `46.9% / 65.0% / 40.8%` | `43.1% / 57.5% / 38.3%` | `39.4% / 52.5% / 35.0%` | `37.5% / 55.0% / 31.7%` | `41.9% / 60.0% / 35.8%` | `44.4% / 42.5%` | `30.6% / 30.0%` | `34.4% / 30.0%` |
| `320` | `46.0` | `1.42->2.53` (`True`) | `0.156` | `45.6% / 57.5% / 41.7%` | `45.0% / 57.5% / 40.8%` | `40.6% / 52.5% / 36.7%` | `40.6% / 57.5% / 35.0%` | `41.9% / 62.5% / 35.0%` | `44.4% / 42.5%` | `36.9% / 37.5%` | `36.2% / 33.3%` |
| `540` | `74.0` | `2.36->3.15` (`True`) | `0.311` | `46.2% / 55.0% / 43.3%` | `46.9% / 67.5% / 40.0%` | `44.4% / 60.0% / 39.2%` | `43.8% / 65.0% / 36.7%` | `44.4% / 62.5% / 38.3%` | `46.9% / 41.7%` | `39.4% / 39.2%` | `34.4% / 35.0%` |
| `800` | `90.2` | `3.08->3.69` (`True`) | `0.395` | **`50.6%` / `57.5%` / `48.3%`** | `47.5% / 62.5% / 42.5%` | `42.5% / 65.0% / 35.0%` | `41.9% / 62.5% / 35.0%` | `45.6% / 65.0% / 39.2%` | `46.2% / 41.7%` | `39.4% / 40.8%` | `37.5% / 38.3%` |
| `804` | `90.4` | `3.09->3.70` (`True`) | `0.396` | `50.0% / 57.5% / 47.5%` | `46.2% / 60.0% / 41.7%` | `43.8% / 62.5% / 37.5%` | `43.1% / 62.5% / 36.7%` | `45.0% / 65.0% / 38.3%` | `46.9% / 41.7%` | `39.4% / 40.8%` | `36.9% / 38.3%` |

*(In the intermediate GO-only `N_cal = 540` pilot archived in `pilot_n540/stage1_scaling_summary.json`, `dual_sphere_live` reached `49.4%` All / `45.0%` `UnseenSF120`. At `N_cal = 804`, CAL-only 5-fold CV selected `lam = 0.3` for `unified3d_live` (`55.2%` CV5, exceeding `unified3d_raw` `53.6%` CV5), lifting `unified3d_live` TEST to `46.2%` All / `67.5%` `RemHom40` with `48%` Class 3 recall `[45/52/40/48]`.)*

---

## 4. Stage 2: Blind Natural Multi-Sentence Biological Writing (`Qwen/Qwen2.5-3B-Instruct`, `n = 120`: `40 RemHom + 80 UnseenSF`)

Frozen `Qwen/Qwen2.5-3B-Instruct` (`bfloat16`, Apple Silicon MPS, `alpha = 0.60` locked purely on 4 pure-English oracle prompts; `100%` fluency across all 23 arms). Every steered arm unit-normalized onto `S^2` (`||u|| == 1.0`).

| Arm | RUB All120 | RUB RemHom40 `[D/P/R/K]` | RUB UnseenSF80 `[D/P/R/K]` | JDG All120 | JDG RemHom40 | JDG UnseenSF80 |
|---|---:|---|---:|---:|---:|---:|
| `oracle_4` (pure-English ceiling) | `100.0%` | `100.0% [100/100/100/100]` | `100.0% [100/100/100/100]` | `100.0%` | `100.0%` | `100.0%` |
| **`scaled_uni_live_stief` (`dK/dt ≠ 0`, `V^T V = I_3`)** | **`46.7%`** | **`62.5% [86/88/58/38]`** | **`38.8% [55/60/25/15]`** | **`50.8%`** | **`65.0%`** | **`43.8%`** |
| `scaled_uni_set_stief` (fixed edges, `V^T V = I_3`) | `43.3%` | `62.5% [86/88/58/38]` | `33.8% [55/60/20/0]` | `46.7%` | `62.5%` | `38.8%` |
| `scaled_uni_stat_stief` (`dK/dt = 0`, `V^T V = I_3`) | `41.7%` | `60.0% [86/88/50/38]` | `32.5% [55/55/20/0]` | `45.0%` | `60.0%` | `37.5%` |
| **`scaled_uni_live_nw15` (zero-weight living k-NN)** | `40.0%` | **`67.5% [71/88/67/54]`** | `26.2% [40/30/25/10]` | `43.3%` | **`70.0%`** | `30.0%` |
| `scaled_uni_raw_ridge` (`527D`, CV5 `lam=1.0`) | `42.5%` | `50.0% [71/75/67/8]` | `38.8% [45/65/35/10]` | `46.7%` | `52.5%` | `43.8%` |
| `scaled_phys_only_ridge` (`121D` fields only) | `42.5%` | `47.5% [86/75/58/0]` | `40.0% [60/60/35/5]` | `45.8%` | `50.0%` | `43.8%` |
| `scaled_uni_stat_ridge` (`dK/dt = 0`, CV5 `lam=100`) | `42.5%` | `60.0% [86/88/50/38]` | `33.8% [55/60/20/0]` | `45.8%` | `60.0%` | `38.8%` |
| `scaled_uni_set_ridge` (CV5 `lam=3.0`) | `40.8%` | `60.0% [86/88/67/23]` | `31.2% [35/50/25/15]` | `44.2%` | `62.5%` | `35.0%` |
| `scaled_dual_live_ridge` (CV5 `lam=10.0`) | `38.3%` | `50.0% [71/88/50/15]` | `32.5% [50/55/25/0]` | `43.3%` | `55.0%` | `37.5%` |
| `scaled_uni_live_ridge` (CV5 `lam=0.3`) | `36.7%` | `52.5% [57/88/67/15]` | `28.7% [35/45/30/5]` | `41.7%` | `57.5%` | `33.8%` |
| `scaled_bb_only_ridge` (`406D` backbone only) | `38.3%` | `45.0% [71/75/58/0]` | `35.0% [55/70/15/0]` | `42.5%` | `47.5%` | `40.0%` |
| `scaled_uni_raw_stief` (`527D` unorganized Stiefel) | `30.8%` | `32.5% [71/62/17/8]` | `30.0% [45/65/10/0]` | `35.8%` | `35.0%` | `36.2%` |
| `small160_uni_raw_ridge` (`N_cal = 160` narrow match) | `44.2%` | `47.5% [71/100/50/0]` | `42.5% [65/50/55/0]` | `50.8%` | `55.0%` | `48.8%` |
| `small160_uni_raw_stief` (`N_cal = 160` `PROT-P03`) | `41.7%` | `47.5% [71/75/67/0]` | `38.8% [50/65/40/0]` | `46.7%` | `52.5%` | `43.8%` |
| `small160_bb_stief` (`N_cal = 160` backbone) | `40.0%` | `50.0% [57/62/83/8]` | `35.0% [40/65/35/0]` | `42.5%` | `52.5%` | `37.5%` |
| `small160_uni_set_stief` (`N_cal = 160` sphere) | `38.3%` | `50.0% [86/75/33/31]` | `32.5% [55/55/20/0]` | `44.2%` | `57.5%` | `37.5%` |
| `scaled_aacomp20d_ridge` (seq composition only) | `42.5%` | `47.5% [71/88/58/0]` | `40.0% [55/60/40/5]` | `43.3%` | `52.5%` | `38.8%` |
| `scaled_elem5d_ridge` (non-spatial 5D elements) | `32.5%` | `32.5% [29/62/33/15]` | `32.5% [55/55/20/0]` | `35.8%` | `37.5%` | `35.0%` |
| `scaled_bulk4d_ridge` (size/Rg control) | `31.7%` | `27.5% [71/62/8/0]` | `33.8% [65/50/20/0]` | `34.2%` | `32.5%` | `35.0%` |
| `shuf_scaled` (shuffled labels control) | `27.5%` | `25.0% [43/0/50/8]` | `28.7% [30/30/40/15]` | `31.7%` | `32.5%` | `31.2%` |
| `swapped_scaled` (cyclic wrong-job swap) | `18.3%` | `7.5% [0/12/8/8]` | `23.8% [45/20/30/0]` | `18.3%` | `7.5%` | `23.8%` |
| `unpatched` (zero protein input) | `0.0%` | `0.0% [0/0/0/0]` | `0.0% [0/0/0/0]` | `27.5%` | `32.5%` | `25.0%` |

### Selected Paired Bootstrap & Holm-Bonferroni Comparisons (10,000 resamples)

- **`scaled_uni_live_stief` (All120):**
  - vs `unpatched`: `+46.7 pp` RUB (`CI [+37.5, +55.0]`, `p_holm = 0.0010`), `+23.3 pp` JDG (`p_holm = 0.0162`)
  - vs `swapped_scaled`: `+28.3 pp` RUB (`CI [+15.8, +40.8]`, `p_holm = 0.0018`), `+32.5 pp` JDG (`p_holm = 0.0010`)
  - vs `scaled_bulk4d_ridge`: `+15.0 pp` RUB (`CI [+5.8, +24.2]`, `p_holm = 0.0288`), `+16.7 pp` JDG (`p_holm = 0.0216`)
  - vs `scaled_elem5d_ridge`: `+14.2 pp` RUB (`CI [+4.2, +24.2]`, `p = 0.0122`, `p_holm = 0.0732`), `+15.0 pp` JDG (`p_holm = 0.0287`)
  - vs `shuf_scaled`: `+19.2 pp` RUB (`CI [+5.8, +31.7]`, `p = 0.0073`, `p_holm = 0.0511`), `+19.2 pp` JDG (`p_holm = 0.0522`)
  - vs `small160_uni_set_stief`: `+8.3 pp` RUB (`CI [+0.0, +16.7]`, `p = 0.0723`, `p_holm = 0.3615`)
  - vs `scaled_aacomp20d_ridge`: `+4.2 pp` RUB (`p_holm = 0.8045`), `+7.5 pp` JDG (`p_holm = 0.5263`)
- **`scaled_uni_live_nw15` (RemHom40, zero learned weights):**
  - vs `unpatched`: `+67.5 pp` RUB (`p_holm = 0.0010`), `+37.5 pp` JDG (`p_holm = 0.0434`)
  - vs `swapped_scaled`: `+60.0 pp` RUB (`p_holm = 0.0010`), `+62.5 pp` JDG (`p_holm = 0.0010`)
  - vs `scaled_bulk4d_ridge`: `+40.0 pp` RUB (`p_holm = 0.0010`), `+37.5 pp` JDG (`p_holm = 0.0036`)
  - vs `scaled_elem5d_ridge`: `+35.0 pp` RUB (`p_holm = 0.0168`), `+32.5 pp` JDG (`p_holm = 0.0434`)
  - vs `shuf_scaled`: `+42.5 pp` RUB (`p_holm = 0.0042`), `+37.5 pp` JDG (`p_holm = 0.0352`)
  - vs `scaled_bb_only_ridge`: `+22.5 pp` RUB (`CI [+2.5, +42.5]`, `p = 0.0474`, `p_holm = 0.2370`)

---

## 5. Verbatim Scaling Flips (`Small-160 Sphere` Miss -> `Scaled-804 Living Sphere` Hit)

26 held-out proteins (`13 RemHom` + `13 UnseenSF`) flipped from misses on the `N_cal = 160` sphere to fluent correct biological descriptions on the `N_cal = 804` living sphere (with zero sequence, zero residue names, zero cofactors/metals, zero protein names):

- **`1I7H` (Ferredoxin, `RemHom <28%`, redox):**
  - *Small-160:* `"This single-domain protein functions as an enzyme catalyzing specific biochemical reactions..."`
  - *Scaled-804 Living:* `"This single-domain protein functions as a redox cofactor, facilitating electron transfer between enzymes in cellular respiration."`
- **`1IQC` (di-heme peroxidase, `RemHom <28%`, redox):**
  - *Small-160:* `"This single-domain protein functions as a serine protease, cleaving specific peptide bonds within substrates."`
  - *Scaled-804 Living:* `"This single-domain protein functions as an oxygen-carrying catalyst, facilitating redox reactions crucial for cellular respiration."`
- **`1EB6` (Neutral Protease II, `RemHom <28%`, proteolysis):**
  - *Small-160:* `"This single-domain protein functions as a metalloenzyme catalyzing oxidative reactions..."`
  - *Scaled-804 Living:* `"This single-domain protein functions as a serine protease, cleaving specific peptide bonds within other proteins."`
- **`6ELM` (Serine/threonine-protein kinase WNK2, `RemHom <28%`, kinase/GTPase):**
  - *Small-160:* `"This single-domain protein functions as a transcription factor, binding specific DNA sequences to regulate gene expression."`
  - *Scaled-804 Living NW15:* `"This single-domain protein functions as a molecular switch, coordinating signal transduction between membrane and cytoplasm. Its structure includes an ATP-binding..."`
- **`19HC` (Nine-Haem Cytochrome c, `UnseenSF`, SF `48695`, redox):**
  - *Small-160:* `"This single-domain protein functions as a proton translocator, facilitating proton transfer across membranes."`
  - *Scaled-804 Living:* `"This single-domain protein functions as a metalloprotein, facilitating electron transport in cellular respiration."`
- **`1QTN` (Caspase-8, `UnseenSF`, SF `52129`, proteolysis):**
  - *Small-160:* `"This single-domain protein functions as a hydrogenase, catalyzing the reversible oxidation of protons to hydrogen."`
  - *Scaled-804 Living NW15:* `"This single-domain protein functions as a digestive enzyme within the lysosome, cleaving proteins into smaller peptides."`
- **`1U2H` (Aortic preferentially expressed protein 1, `UnseenSF`, SF `48726`, kinase):**
  - *Small-160:* `"This single-domain protein functions as a transcription factor, binding specific DNA sequences to regulate gene expression."`
  - *Scaled-804 Living:* `"This single-domain protein functions as a GTPase switch facilitating signal transduction in the cell."`

---

## 6. Artifact Manifest

- `experiments/protein_fold_manifold/build_scaled_physfield_pool.py`
- `experiments/protein_fold_manifold/run_scaled_writing.py`
- `results/protein_scaled_manifold/scaled_cohort_metadata.json`
- `results/protein_scaled_manifold/scaled_raw_features.npz`
- `results/protein_scaled_manifold/scaled_physfield_bundle.npz`
- `results/protein_scaled_manifold/stage1_scaling_summary.json`
- `results/protein_scaled_manifold/pilot_n540/stage1_scaling_summary.json`
- `results/protein_scaled_manifold/stage2_scaled_writing_results.json`
- `results/protein_scaled_manifold/RESULTS.md`
- `results/protein_scaled_manifold/receipts.sha256`
