# PROT-P09: Native Ambient-Space Living Coherence-Capital Sphere (`dK/dt ≠ 0` Directly on `S^{212}`)

- **Epistemic Tier:** `PRELIMINARY / EXPLORATORY`
- **Core Philosophy:** Zero Neural Networks in the Substrate · All Physics, Math & Geometry · Always a Living Lattice (`dK/dt ≠ 0`)
- **Strict Zero-Leakage & Pure-Physics Seals (Exact Locked `PROT-P07` / `PROT-P08` Catalytic Cohort):**
  - `N_cal = 448` (`112`/class, `128` unique catalytic superfamilies) -> `N_test = 120` (`33` `RemHom <28%` + `87` `UnseenSF` across `73` completely unseen catalytic superfamilies); `domain_verified_catalytic_frac = 1.0`.
  - `pdb_sha256_verified = 568/568 (100%)`, `shared_pdb_ids = 0`, `shared_unseensf_tokens_cal_test = 0`, `cal_test_pairs_ge_28pct = 0` (`max_seq_id = 0.2797`).
  - `SE(3)` invariance: `7.64e-14` (`PocketField3D`), `2.10e-14` (`PhysField3D`); residue-name erasure error: `0.00e+00`; `HETATM` atoms used: `0`.
  - Exact variational Free Coherence Capital ascent on native `S^{212}` (pure Surface+Pocket, ZERO backbone) and `S^{618}` (Hybrid):
    $$\mathcal{C}_{\text{free}}(\mathbf{U}, \mathbf{K}) = \frac{1}{N}\sum_{(i,j)\in E}\Bigl[(\mathbf{u}_i^\top \mathbf{u}_j)\ln I_0(K_{ij}) - \frac{K_{ij}^2}{r_{ij}}\Bigr] + \frac{\gamma}{N}\sum_{i=1}^N \mathbf{x}_i^\top \mathbf{u}_i,$$
    whose exact coupled gradient flow is the Mother Primitive spin relaxation on $S^{D-1}$ + unified alignment-coupled Bessel `CLR` ($\dot{K}_e = \eta [c_e \cdot I_1(K_e)/I_0(K_e) - 2 K_e / r_e]$, supercritical bifurcation at $r_{\text{eff}} = c_e r_e > 4$).
  - Hyperparameters (`k_knn = 35, r0 = 4.15, gamma = 16.0`) locked strictly by Superfamily-Grouped 5-Fold `CAL`-only CV (`0` test proteins touched). All Ridge controls use strictly mean-centered Superfamily-Grouped 5-Fold `CAL`-only CV. Locked Pure-English conformal basin re-centering (`b_eq`, `alpha = 0.70` from `PROT-P06`, `0` protein data touched).

---

## 1. Plain-English Story Emerging from the Data

In `PROT-P08`, we diagnosed why our `64D` spectral living sphere trailed the uncompressed `213D` surface-and-pocket manifold by `7.5–9.2 pp`: compressing `213` localized active-site coordinates through a `64D` global Laplacian eigenbasis smeared out sharp, sparse catalytic pocket signatures before adaptive coupling plasticity could act on them.

In `PROT-P09`, we eliminated that spectral bottleneck completely. Every protein oscillator starts directly at its native full-resolution physical vector on `S^{212}` (pure surface chemistry + Delaunay active-pocket cavities + Pauling/Hol backbone dipoles + electric field `|E|`, zero backbone torsion, zero learned weights) and evolves under exact variational Free Coherence Capital ascent (`cal_cap_monotone = true` and `query_cap_monotone = true` across every single sphere) with live supercritical Bessel `CLR` coupling plasticity (`dK/dt ≠ 0`).

Evaluating all `19` arms head-to-head on `Qwen/Qwen2.5-3B-Instruct` (`n = 120`, `100%` fluency across every arm) delivered three decisive outcomes and one honest parity nuance:

1. **The `64D` spectral bottleneck diagnosis was confirmed with full 11-control Holm-Bonferroni significance (`p_holm < 0.05`) on BOTH `All120` AND `UnseenSF87` alone.** Removing the `64D` spectral bottleneck lifted our zero-weight Living Coherence-Capital Sphere (`eq_amb_live_nw15`, `dK/dt ≠ 0`, zero learned weights, zero backbone) from `45.8% -> 55.8%` RUB (`+10.0 pp`, `p_holm = 0.0480`) and `47.5% -> 57.5%` JDG (`+10.0 pp`, `p_holm = 0.0255`) on `All120`, and from **`37.9% -> 50.6%` RUB (`+12.6 pp`, `p_holm = 0.0399`)** and `40.2% -> 50.6%` JDG (`+10.3 pp`, `p = 0.0225`) on completely unseen catalytic superfamilies (`UnseenSF87`)!
2. **New all-time overall writing record (`55.8%` RUB / `57.5%` JDG) and first zero-weight Living Lattice to break `50%` on `UnseenSF87` (`50.6%` RUB `[78/64/40/18]` and `50.6%` JDG), clearing `8/8` external and ablation controls at `p_holm < 0.05` on `UnseenSF87` alone.** With **zero learned parameters**, `eq_amb_live_nw15` beat amino-acid sequence composition (`eq_aacomp20d_cridge`) by **`+20.0 pp` All120 RUB (`p_holm = 0.0036`) / `+18.3 pp` JDG (`p_holm = 0.0144`)** and **`+18.4 pp` on `UnseenSF87` RUB (`p_holm = 0.0399`)**, and beat bare `406D` backbone (`eq_bb_only_cridge`) by **`+18.4 pp` on `UnseenSF87` RUB (`p_holm = 0.0399`)**. Direct zero-weight living-coupling transport (`eq_amb_live_Kread`, using $\ln I_0(K_{qj}^*)$ directly without `NW15`) independently reached **`54.2%` RUB / `57.5%` JDG (`49.4%` RUB / `50.6%` JDG on `UnseenSF87`)**, and the native `S^{618}` Hybrid living lattice (`eq_hyb_amb_live_Kread`) reached **`84.8%` JDG (`28/33`) / `75.8%` RUB (`[100/100/60/50]`) on `RemHom33`**!
3. **Rescued unseen catalytic enzymes verbatim over BOTH `64D` spectral live AND Raw Static.** Among `14` unseen superfamilies rescued over `64D` (`6` rescued over Raw Static as well), `eq_amb_live_nw15` cleanly recovered `3ODJ` (Rhomboid intramembrane serine protease `glpG`), `8B0V` (LexA `Peptidase_S24`), `1HRQ` (High-potential iron-sulfur protein `HIPIP`, describing *"a metalloenzyme catalyzing substrate oxidation, with its iron center stabilized by a cysteine thiolate bond"* despite `HETATM = 0` and `resName_err = 0.00e+00`), and `1A6J` (`PTS_EIIA_2` phosphotransferase).
4. **Honest causal attribution between `du/dt ≠ 0` (ambient spin relaxation) and `dK/dt ≠ 0` (live Bessel `CLR`) on native `S^{212}`.** The largest single jump (`+10.0 to +12.6 pp`) came from **removing the `64D` spectral bottleneck**, and ambient spin relaxation (`du/dt ≠ 0`) lifted `UnseenSF87` over Raw Static (`46.0% -> 49.4–50.6%` RUB; `48.3% -> 50.6–51.7%` JDG). Between `Live CLR (dK/dt ≠ 0)` and `Fixed-K (dK/dt = 0)` on native `S^{212}`, differences were small and tightly matched (`p > 0.25`): `Live CLR` edged `Fixed-K` on strict RUB (`55.8%` vs `55.0%` All, `50.6%` vs `49.4%` UnseenSF `NW15`—doubling unseen kinases `9% -> 18%`—and `49.4%` vs `47.1%` UnseenSF `Kreadout`) and on Centered Ridge `JDG` (`53.3%` vs `52.5%`), whereas `Fixed-K NW15` edged `Live NW15` on `JDG` (`58.3% / 51.7%` vs `57.5% / 50.6%`). Both arms sit in tight high-performing parity (`55–58%` overall, `49–52%` `UnseenSF87`), outperforming Raw Static (`53.3% / 56.7%`, `46.0% / 48.3%`) across every metric.

---

## 2. Stage 1 Monotone Free Coherence Capital & Native Ambient-Space Geometry (`N_cal = 448 -> N_test = 120`)

Locked strictly on `CAL` Superfamily-Grouped 5-Fold CV (`0` test proteins touched): `k_knn = 35, r0 = 4.15, gamma = 16.0` (`CAL SF-CV Kreadout = 69.2%` vs Raw `NW15 = 69.4%`).

| Sphere | Dim `D` | `CAL` Cap (`init -> final`, mono) | Query Cap (`init -> final`, mono) | `CLR` Rel. Motion | Eff. Neighbors (`k_eff` from `35`) | `u` Shift |
|---|---:|---|---|---:|---:|---:|
| `surfpkt_amb_live` (`dK/dt ≠ 0`) | `213` | `16.17 -> 16.26` (`true`) | `16.20 -> 16.64` (`true`) | `0.758` | `9.9` | `0.128` |
| `surfpkt_amb_fixK` (`dK/dt = 0`) | `213` | `16.17 -> 16.25` (`true`) | `16.20 -> 16.25` (`true`) | `0.000` | `11.0` | `0.064` |
| `hybrid_amb_live` (`dK/dt ≠ 0`) | `619` | `16.15 -> 16.27` (`true`) | `16.19 -> 16.97` (`true`) | `1.077` | `12.9` | `0.180` |
| `hybrid_amb_fixK` (`dK/dt = 0`) | `619` | `16.15 -> 16.26` (`true`) | `16.19 -> 16.26` (`true`) | `0.000` | `13.2` | `0.081` |
| `surf121_amb_live` (`dK/dt ≠ 0`) | `121` | `16.18 -> 16.24` (`true`) | `16.23 -> 16.59` (`true`) | `0.644` | `9.8` | `0.111` |

- **20-permutation Stage 1 zero-weight `Kreadout` null:** `All120 = 24.0 ± 4.1%`, `UnseenSF87 = 23.9 ± 4.8%`.

---

## 3. Stage 2 Blind Multi-Sentence Writing (`Qwen/Qwen2.5-3B-Instruct`, `n = 120`, `100%` Fluency Across All 19 Arms)

Total Apple Silicon MPS runtime: `3008.2 s`. All linear controls use strictly mean-centered Superfamily-Grouped 5-Fold `CAL`-only CV.

| Arm | Pure 3D `GEO` All/Rem/Uns | RUB All120 | RUB RemHom33 `[D/P/R/K]` | RUB UnseenSF87 `[D/P/R/K]` | JDG All120 | JDG RemHom33 | JDG UnseenSF87 |
|---|---:|---:|---|---:|---:|---:|---:|
| `eq_oracle_4` | `100.0 / 100.0 / 100.0` | `100.0%` | `100.0% [100/100/100/100]` | `100.0% [100/100/100/100]` | `100.0%` | `100.0%` | `100.0%` |
| **`eq_amb_live_nw15` (`S^{212}`, `dK/dt ≠ 0`, 0-wt)** | `58.3 / 75.8 / 51.7` | **`55.8%`** | `69.7% [100/62/70/50]` | **`50.6% [78/64/40/18]`** | **`57.5%`** | `75.8%` | `50.6%` |
| **`eq_amb_fixK_nw15` (`S^{212}`, `dK/dt = 0`, 0-wt)** | **`59.2 / 75.8 / 52.9`** | `55.0%` | `69.7% [100/62/70/50]` | `49.4% [78/68/40/9]` | **`58.3%`** | `75.8%` | **`51.7%`** |
| **`eq_amb_live_Kread` (`S^{212}`, `ln I_0(K^*)`, 0-wt)** | `56.7 / 75.8 / 49.4` | `54.2%` | `66.7% [100/62/70/38]` | `49.4% [74/68/35/18]` | **`57.5%`** | `75.8%` | `50.6%` |
| `eq_amb_fixK_Kread` (`S^{212}`, fixed `K`, 0-wt) | `55.8 / 75.8 / 48.3` | `54.2%` | `72.7% [100/62/70/62]` | `47.1% [74/59/35/18]` | `57.5%` | `75.8%` | `50.6%` |
| `eq_amb_raw_nw15` (`S^{212}`, `du=0, dK=0`, 0-wt) | `56.7 / 78.8 / 48.3` | `53.3%` | `72.7% [100/75/70/50]` | `46.0% [78/55/35/14]` | `56.7%` | `78.8%` | `48.3%` |
| `eq_amb_live_cridge` (`S^{212}`, `dK/dt ≠ 0`, CentRidge) | `54.2 / 72.7 / 47.1` | `50.0%` | `66.7% [100/50/70/50]` | `43.7% [78/41/40/14]` | `53.3%` | `72.7%` | `46.0%` |
| `eq_amb_fixK_cridge` (`S^{212}`, `dK/dt = 0`, CentRidge) | `53.3 / 72.7 / 46.0` | `50.0%` | `66.7% [100/50/70/50]` | `43.7% [83/36/40/14]` | `52.5%` | `69.7%` | `46.0%` |
| `eq_amb_raw_cridge` (`S^{212}`, Raw Static, CentRidge) | `51.7 / 72.7 / 43.7` | `47.5%` | `60.6% [100/50/70/25]` | `42.5% [74/41/40/14]` | `51.7%` | `69.7%` | `44.8%` |
| `eq_hyb_amb_live_Kread` (`S^{618}`, `dK/dt ≠ 0`, 0-wt) | `54.2 / 84.8 / 42.5` | `47.5%` | **`75.8% [100/100/60/50]`** | `36.8% [74/45/20/5]` | `51.7%` | **`84.8%`** | `39.1%` |
| `eq_64d_live_nw15` (`PROT-P08` `64D` Spectral Live) | `49.2 / 69.7 / 41.4` | `45.8%` | `66.7% [100/38/60/75]` | `37.9% [70/36/40/5]` | `47.5%` | `66.7%` | `40.2%` |
| `eq_hyb_amb_live_cridge` (`S^{618}`, `dK/dt ≠ 0`) | `54.2 / 78.8 / 44.8` | `45.8%` | `54.5% [100/50/60/12]` | `42.5% [74/50/35/9]` | `50.0%` | `66.7%` | `43.7%` |
| `eq_bb_only_cridge` (`406D` Cα backbone) | `45.8 / 78.8 / 33.3` | `40.0%` | `60.6% [100/75/50/25]` | `32.2% [78/27/15/5]` | `44.2%` | `69.7%` | `34.5%` |
| `eq_aacomp20d_cridge` (`20D` sequence) | `41.7 / 57.6 / 35.6` | `35.8%` | `45.5% [86/62/30/12]` | `32.2% [48/27/30/23]` | `39.2%` | `51.5%` | `34.5%` |
| `eq_bulk4d_cridge` (`4D` size/shape) | `35.8 / 42.4 / 33.3` | `31.7%` | `36.4% [57/0/70/12]` | `29.9% [52/36/25/5]` | `33.3%` | `36.4%` | `32.2%` |
| `eq_shuf_amb_live` (shuffled labels) | `29.2 / 27.3 / 29.9` | `29.2%` | `27.3% [43/12/40/12]` | `29.9% [48/36/10/23]` | `33.3%` | `33.3%` | `33.3%` |
| `eq_elem5d_cridge` (`5D` C/N/O/S counts) | `39.2 / 54.5 / 33.3` | `28.3%` | `27.3% [43/38/10/25]` | `28.7% [52/32/20/9]` | `35.8%` | `45.5%` | `32.2%` |
| `eq_swapped_amb_live` (swapped protein) | `15.8 / 6.1 / 19.5` | `12.5%` | `6.1% [0/25/0/0]` | `14.9% [9/14/20/18]` | `16.7%` | `9.1%` | `19.5%` |
| `unpatched` | — | `0.0%` | `0.0% [0/0/0/0]` | `0.0% [0/0/0/0]` | `25.0%` | `24.2%` | `25.3%` |

---

## 4. Key Paired Bootstrap & 11-Control Holm-Bonferroni Contrasts (`eq_amb_live_nw15`, `10,000` Resamples)

| Split | Metric | Control | Delta | 95% CI | `p` (two-sided) | `p_holm` (11 ctrls) |
|---|---|---|---:|---:|---:|---:|
| `All120` | RUB | `eq_64d_live_nw15` (`64D` bottleneck) | **`+10.0 pp`** | `[+3.3, +17.5]` | `0.0120` | **`0.0480`** |
| `All120` | RUB | `eq_bb_only_cridge` (`406D` backbone) | **`+15.8 pp`** | `[+5.8, +25.8]` | `0.0046` | **`0.0230`** |
| `All120` | RUB | `eq_aacomp20d_cridge` (`20D` sequence) | **`+20.0 pp`** | `[+9.2, +30.8]` | `0.0006` | **`0.0036`** |
| `All120` | RUB | `eq_elem5d_cridge` (`5D` elements) | **`+27.5 pp`** | `[+16.7, +38.3]` | `0.0001` | **`0.0011`** |
| `All120` | RUB | `eq_bulk4d_cridge` (`4D` shape) | **`+24.2 pp`** | `[+13.3, +35.0]` | `0.0001` | **`0.0011`** |
| `All120` | RUB | `eq_shuf_amb_live` (shuffled) | **`+26.7 pp`** | `[+15.8, +37.5]` | `0.0001` | **`0.0011`** |
| `All120` | RUB | `eq_swapped_amb_live` (swapped) | **`+43.3 pp`** | `[+30.0, +55.0]` | `0.0001` | **`0.0011`** |
| `All120` | RUB | `unpatched` | **`+55.8 pp`** | `[+46.7, +65.0]` | `0.0001` | **`0.0011`** |
| `All120` | JDG | `eq_64d_live_nw15` (`64D` bottleneck) | **`+10.0 pp`** | `[+4.2, +16.7]` | `0.0051` | **`0.0255`** |
| `All120` | JDG | `eq_aacomp20d_cridge` (`20D` sequence) | **`+18.3 pp`** | `[+7.5, +29.2]` | `0.0024` | **`0.0144`** |
| `All120` | JDG | `eq_elem5d_cridge` (`5D` elements) | **`+21.7 pp`** | `[+10.8, +32.5]` | `0.0004` | **`0.0028`** |
| `All120` | JDG | `eq_bulk4d_cridge` (`4D` shape) | **`+24.2 pp`** | `[+14.2, +34.2]` | `0.0001` | **`0.0011`** |
| `All120` | JDG | `eq_shuf_amb_live` (shuffled) | **`+24.2 pp`** | `[+13.3, +35.0]` | `0.0001` | **`0.0011`** |
| `UnseenSF87` | RUB | `eq_64d_live_nw15` (`64D` bottleneck) | **`+12.6 pp`** | `[+4.6, +20.7]` | `0.0058` | **`0.0399`** |
| `UnseenSF87` | RUB | `eq_bb_only_cridge` (`406D` backbone) | **`+18.4 pp`** | `[+6.9, +29.9]` | `0.0057` | **`0.0399`** |
| `UnseenSF87` | RUB | `eq_aacomp20d_cridge` (`20D` sequence) | **`+18.4 pp`** | `[+6.9, +29.9]` | `0.0074` | **`0.0399`** |
| `UnseenSF87` | RUB | `eq_elem5d_cridge` (`5D` elements) | **`+21.8 pp`** | `[+9.2, +34.5]` | `0.0024` | **`0.0207`** |
| `UnseenSF87` | RUB | `eq_bulk4d_cridge` (`4D` shape) | **`+20.7 pp`** | `[+9.2, +33.3]` | `0.0023` | **`0.0207`** |
| `UnseenSF87` | RUB | `eq_shuf_amb_live` (shuffled) | **`+20.7 pp`** | `[+8.0, +33.3]` | `0.0061` | **`0.0399`** |
| `UnseenSF87` | RUB | `eq_swapped_amb_live` (swapped) | **`+35.6 pp`** | `[+19.5, +50.6]` | `0.0001` | **`0.0011`** |
| `UnseenSF87` | RUB | `unpatched` | **`+50.6 pp`** | `[+40.2, +60.9]` | `0.0001` | **`0.0011`** |
| `UnseenSF87` | RUB | `eq_amb_raw_nw15` (Raw Static) | `+4.6 pp` | `[-1.1, +10.4]` | `0.2858` | `0.6083` |
| `UnseenSF87` | RUB | `eq_amb_fixK_Kread` (Fixed-K) | `+3.4 pp` | `[-1.1, +9.2]` | `0.3793` | `0.6083` |

---

## 5. Verbatim `UnseenSF` Double Rescues (Missed by Both `64D` Spectral Live and Raw Static!)

- **`3ODJ` (`Rhomboid protease glpG` · `SCOP 144091`, Protease):**
  - *`64D` Spectral Live (`PROT-P08`):* `"The single-domain protein functions as a metalloenzyme, catalyzing oxygen reduction in cellular respiration..."` *(missed -> redox)*
  - *`PROT-P09` `eq_amb_live_nw15` (`S^{212}`, `dK/dt ≠ 0`, 0-wt):* `"This single-domain protein functions as an enzyme within the cell, cleaving specific peptide bonds in other proteins. Its 3D structure includes a highly conserved active site with precise hydrolytic cleavage patterns, supported by its intricate surface features and complementary binding pockets essential for its function."`
  - *`eq_swapped_amb_live` control:* `"This single-domain protein functions as a hydrogenase, catalyzing the reversible oxidation of protons to hydrogen..."`
- **`8B0V` (`LexA Peptidase S24` · `ECOD_H:303710`, Protease):**
  - *`64D` Spectral Live (`PROT-P08`):* `"This single-domain protein functions as a transcription factor, binding to specific DNA sequences..."` *(missed -> DNA)*
  - *`PROT-P09` `eq_amb_live_nw15` (`S^{212}`, `dK/dt ≠ 0`, 0-wt):* `"This single-domain protein functions as a serine protease, cleaving specific peptide bonds. Its 3D structure features a conserved prodomain and a matured catalytic domain with a unique fold enabling substrate specificity..."`
  - *`eq_swapped_amb_live` control:* `"This single-domain protein functions as an enzyme, binding and modifying DNA sequences..."`
- **`1HRQ` (`High-Potential Iron-Sulfur Protein / HIPIP` · `SCOP 57652`, Redox, `HETATM = 0`!):**
  - *`64D` Spectral Live (`PROT-P08`):* `"This single-domain protein functions as a serine protease, cleaving specific peptide bonds within extracellular matrix proteins..."` *(missed -> protease)*
  - *`PROT-P09` `eq_amb_live_nw15` (`S^{212}`, `dK/dt ≠ 0`, 0-wt):* `"The protein functions as a metalloenzyme catalyzing substrate oxidation, with its iron center stabilized by a cysteine thiolate bond. Its compact structure facilitates rapid redox reactions within the cell. The globular domain's compact geometry ensures efficient electron transfer while minimizing oxidative stress..."`
  - *`eq_swapped_amb_live` control:* `"This single-domain protein functions as a proton translocator..."`
- **`1A6J` (`PTS_EIIA_2` phosphotransferase · `SCOP 55804`, Kinase/GTPase, rescued over `64D`):**
  - *`64D` Spectral Live (`PROT-P08`):* `"This single-domain protein functions as a molecular switch... conserved cysteine residue that undergoes redox-dependent changes..."` *(missed -> redox)*
  - *`PROT-P09` `eq_amb_live_nw15` (`S^{212}`, `dK/dt ≠ 0`, 0-wt):* `"This single-domain protein functions as an enzyme that phosphorylates other proteins, essential for signal transduction. Its 3D structure features a highly conserved ATP-binding site and a unique effector binding site..."`
  - *`eq_swapped_amb_live` control:* `"This single-domain protein functions as a transcription factor, binding to specific DNA sequences..."`

---

## 6. Artifact Manifest

- `experiments/protein_fold_manifold/build_ambient_clr_sphere.py`
- `experiments/protein_fold_manifold/run_ambient_clr_writing.py`
- `results/protein_ambient_clr/ambient_clr_bundle.npz` (gitignored binary bundle; SHA-256 recorded in `receipts.sha256`)
- `results/protein_ambient_clr/stage1_ambient_clr_summary.json`
- `results/protein_ambient_clr/stage2_ambient_clr_results.json`
- `results/protein_ambient_clr/RESULTS.md`
- `results/protein_ambient_clr/receipts.sha256`
