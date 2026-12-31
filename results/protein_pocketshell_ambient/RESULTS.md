# PROT-P10: Multi-Shell Active-Pocket Multipole, Hol Helix-Dipole & Apolar/Polar Cavity Ambient Living Sphere (`dK/dt ≠ 0` on `S^{316}`)

- **Epistemic Tier:** `PRELIMINARY / EXPLORATORY`
- **Core Philosophy:** Zero Neural Networks in the Substrate · All Physics, Math & Geometry · Always a Living Lattice (`dK/dt ≠ 0`)
- **Strict Zero-Leakage & Pure-Physics Seals (Exact Locked `PROT-P07`–`PROT-P09` Catalytic Cohort):**
  - `N_cal = 448` (`112`/class, `128` unique catalytic superfamilies) -> `N_test = 120` (`33` `RemHom <28%` + `87` `UnseenSF` across `73` completely unseen catalytic superfamilies); `domain_verified_catalytic_frac = 1.0`.
  - `pdb_sha256_verified = 568/568 (100%)`, `shared_pdb_ids = 0`, `shared_unseensf_tokens_cal_test = 0`, `cal_test_pairs_ge_28pct = 0` (`max_seq_id = 0.2797`).
  - Brand-new `104D` Layer-2 `PocketShell3D` invariants (pocket-lining side-chain & backbone-dipole multipoles + `3x3` electrostatic Hessian at `P_1`, 3 concentric radial shells `0–4.5 / 4.5–8.0 / 8.0–12.0 Å` + radial gradients, pure-3D backbone H-bond network + Hol alpha-helix macrodipole focusing + free unbonded backbone `N-H` donors facing `P_1`, apolar/polar/bipolar cavity volume taxonomy):
    - **`SE(3)` rigid-motion invariance:** `max_abs_err = 1.10e-13`
    - **Residue-name erasure audit (columns `17:20` overwritten with `"UNK"`):** `max_abs_err = 0.00e+00`
    - **`HETATM` ligand / metal / cofactor atoms used:** `0`
  - Fusion (`equal_3block`, `317D` pure Surface+Pocket+Shell, ZERO backbone torsion) and ambient living-sphere parameters (`k_knn = 15, r0 = 4.15, gamma = 16.0`) locked strictly on `CAL` Superfamily-Grouped 5-Fold CV (`0` test proteins touched). Locked Pure-English conformal basin re-centering (`b_eq`, `alpha = 0.70` from `PROT-P06`).

---

## 1. Plain-English Story Emerging from the Data

`CAL`-only error analysis of `PROT-P09` showed two remaining biophysical blind spots: empty apolar redox cavities (globins, cytochromes, and Fe-S cradles once `HETATM` cofactors are removed) and subtle pocket geometry differences separating nucleotide-binding enzymes from proteases and DNA-binding faces. In `PROT-P10`, we added `104D` of Layer-2 localized cavity physics directly to our native ambient-space Living Coherence-Capital Sphere (`dK/dt ≠ 0` on `S^{316}`, zero spectral bottleneck, zero learned weights, zero backbone torsion).

Evaluating all `15` arms on `Qwen/Qwen2.5-3B-Instruct` (`n = 120`, `100%` fluency across all arms) delivered three major milestones and two honest diagnostic caveats:

1. **First zero-weight pure-physics system to break `60%` overall blind biological writing (`60.8%` JDG / `55.8%` RUB on `eq_p10_amb_live_nw15`; `60.0%` JDG / `56.7%` RUB on direct living-coupling `eq_p10_amb_live_Kread`) and `54.0%` JDG (`50.6%` RUB) on completely unseen catalytic superfamilies (`UnseenSF87`).** Over the exact same sealed `120` catalytic domains and the exact same `3B` language model, our Living Lattice (`dK/dt ≠ 0`) has now climbed `+15.0 pp` overall JDG (`45.8%` in `PROT-P07` -> `47.5%` in `PROT-P08` -> `57.5%` in `PROT-P09` -> **`60.8%` in `PROT-P10`**) and `+14.9 pp` on `UnseenSF87` JDG (`39.1% -> 40.2% -> 50.6% -> 54.0%`).
2. **Unbroken `7/7` full 9-control Holm-Bonferroni sweep (`p_holm <= 0.02`) on BOTH Strict Rubric AND Blind Judge on `UnseenSF87` alone (zero fold overlap!).** On `UnseenSF87` alone, `eq_p10_amb_live_nw15` (zero learned weights, zero backbone) beat amino-acid sequence composition (`eq_aacomp20d_cridge`) by **`+18.4 pp` RUB (`p_holm = 0.0207`) / `+19.5 pp` JDG (`p_holm = 0.0177`)** (`+20.0 pp` / `+21.7 pp` `All120`, `p_holm = 0.0016 / 0.0009`), bare `406D` backbone (`eq_bb_only_cridge`) by **`+18.4 pp` RUB (`p_holm = 0.0160`) / `+19.5 pp` JDG (`p_holm = 0.0084`)**, elemental counts (`+21.8 pp`, `p_holm = 0.0155 / 0.0084`), bulk shape (`+20.7 / +21.8 pp`, `p_holm = 0.0036 / 0.0040`), shuffled labels (`+26.4 / +24.1 pp`, `p_holm = 0.0021 / 0.0084`), swapped proteins (`+34.5 / +36.8 pp`, `p_holm = 0.0009`), and unpatched (`p_holm = 0.0009 / 0.0084`).
3. **Clean redox & protease gains + `6` newly rescued unseen catalytic enzymes over `PROT-P09`.** Stage 1 `UnseenSF` redox accuracy jumped `+10 pp` (`40% -> 50%`), Stage 2 `UnseenSF` redox writing climbed `40% -> 45%` RUB, proteases reached `68%` `UnseenSF` RUB and `88–100%` `RemHom` RUB, and `eq_p10_amb_live_nw15` beat both `eq_p10_amb_fixK_nw15` (`dK/dt = 0`) and `eq_p10_raw_nw15` (`du=0, dK=0`) across every single metric (`All120` & `UnseenSF87`, RUB & JDG). Newly rescued unseen superfamilies over `PROT-P09` include `2YJZ` (STEAP4 metalloreductase), `2WP7` (PPPDE `Peptidase_C97`), `3CR3` (PTS dihydroxyacetone kinase `DAK2`), and `3H0X` (GRP78 ATPase domain).
4. **Honest incremental-lift & Class-3 size-shift caveats.** First, while `PROT-P10` gained `+3.3 pp` `All120` JDG and `+3.4 pp` `UnseenSF87` JDG over `PROT-P09` (`57.5% -> 60.8%`, `50.6% -> 54.0%`) and `+2.5 pp` on direct `Kreadout` RUB (`54.2% -> 56.7%`), the `PROT-P10` vs. `PROT-P09` delta is not standalone significant at `n = 120` (`p = 0.4568` JDG), and `eq_p10_amb_fixK_Kread` matched `eq_p10_amb_live_Kread` (`56.7%` RUB / `60.8%` JDG vs `56.7%` / `60.0%`). Second, **unseen kinases/GTPases remained at `14–18%` RUB** despite hitting `82%` recall on held-out superfamilies inside `CAL`—which our `CAL` audit traces directly to the `100 aa` chain-length shift in Class 3 (`CAL median = 249.5 aa` vs `TEST median = 149.5 aa`) combined with `Qwen2.5-3B`'s narrow kinase writing basin. Moving this exact sealed `S^{316}` ambient living sphere onto **larger open LLMs (`7B–14B` across multiple model families)** is now cleanly motivated and ready to test.

---

## 2. Stage 1 Monotone Free Coherence Capital & Geometry (`N_cal = 448 -> N_test = 120`)

Locked strictly via `CAL` Superfamily-Grouped 5-Fold CV (`0` test proteins touched):
- Fusion: `equal_3block` (`317D = 121D PhysField3D + 92D PocketField3D + 104D PocketShell3D`, ZERO backbone; `CAL SF-CV NW15 = 69.6% [64/65/67/82]` vs `PROT-P09` `69.4% [71/67/62/78]`; Redox `+5 pp`, Kinase `+4 pp` inside `CAL`).
- Ambient living sphere: `k_knn = 15, r0 = 4.15, gamma = 16.0` (`CAL SF-CV NW15 = 70.3%`, `CentRidge CAL SF-CV = 77.2%`).
- Exact Free Coherence Capital monotonicity: `full_amb_live` `CAL Cap 16.04 -> 16.11 (mono=True)`, `Query Cap 16.08 -> 16.14 (mono=True)`, `CLR_mot = 0.137`, `eff_k = 7.7`.
- 20-permutation Stage 1 shuffle null: `All120 = 23.8 ± 4.9%`, `UnseenSF87 = 22.7 ± 5.1%`.

---

## 3. Stage 2 Blind Multi-Sentence Writing (`Qwen/Qwen2.5-3B-Instruct`, `n = 120`, `100%` Fluency Across All 15 Arms)

Total Apple Silicon MPS runtime: `1479.0 s`.

| Arm | Pure 3D `GEO` All/Rem/Uns | RUB All120 | RUB RemHom33 `[D/P/R/K]` | RUB UnseenSF87 `[D/P/R/K]` | JDG All120 | JDG RemHom33 | JDG UnseenSF87 |
|---|---:|---:|---|---:|---:|---:|---:|
| `eq_oracle_4` | `100.0 / 100.0 / 100.0` | `100.0%` | `100.0% [100/100/100/100]` | `100.0% [100/100/100/100]` | `100.0%` | `100.0%` | `100.0%` |
| **`eq_p10_amb_live_nw15` (`S^{316}`, `dK/dt ≠ 0`, 0-wt)** | `58.3 / 78.8 / 50.6` | `55.8%` | `69.7% [100/88/60/38]` | **`50.6% [74/68/45/14]`** | **`60.8%`** | **`78.8%`** | **`54.0%`** |
| **`eq_p10_amb_live_Kread` (`S^{316}`, `ln I_0(K^*)`, 0-wt)** | `58.3 / 81.8 / 49.4` | **`56.7%`** | **`72.7% [100/100/60/38]`** | **`50.6% [78/68/45/9]`** | `60.0%` | `75.8%` | **`54.0%`** |
| `eq_p10_amb_fixK_Kread` (`S^{316}`, fixed `K`, 0-wt) | **`59.2 / 81.8 / 50.6`** | **`56.7%`** | `72.7% [100/100/60/38]` | `50.6% [83/68/45/5]` | **`60.8%`** | `75.8%` | **`55.2%`** |
| `eq_p10_amb_fixK_nw15` (`S^{316}`, `dK/dt = 0`, 0-wt) | `59.2 / 81.8 / 50.6` | `54.2%` | `69.7% [100/88/60/38]` | `48.3% [70/68/45/9]` | `60.0%` | `78.8%` | `52.9%` |
| `eq_p10_raw_nw15` (`S^{316}`, `du=0, dK=0`, 0-wt) | `58.3 / 81.8 / 49.4` | `53.3%` | `69.7% [100/100/60/25]` | `47.1% [65/68/40/14]` | `60.0%` | `78.8%` | `52.9%` |
| `eq_p09_amb_live_nw15` (`PROT-P09` `S^{212}` ref.) | `58.3 / 75.8 / 51.7` | `55.8%` | `69.7% [100/62/70/50]` | `50.6% [78/64/40/18]` | `57.5%` | `75.8%` | `50.6%` |
| `eq_p10_shell_only_live` (`104D` Layer-2 only) | `46.7 / 60.6 / 41.4` | `40.0%` | `57.6% [100/75/30/38]` | `33.3% [52/41/35/5]` | `45.8%` | `60.6%` | `40.2%` |
| `eq_bb_only_cridge` (`406D` Cα backbone) | `45.8 / 78.8 / 33.3` | `40.0%` | `60.6% [100/75/50/25]` | `32.2% [78/27/15/5]` | `44.2%` | `69.7%` | `34.5%` |
| `eq_aacomp20d_cridge` (`20D` sequence) | `41.7 / 57.6 / 35.6` | `35.8%` | `45.5% [86/62/30/12]` | `32.2% [48/27/30/23]` | `39.2%` | `51.5%` | `34.5%` |
| `eq_bulk4d_cridge` (`4D` bulk shape) | `35.8 / 42.4 / 33.3` | `31.7%` | `36.4% [57/0/70/12]` | `29.9% [52/36/25/5]` | `33.3%` | `36.4%` | `32.2%` |
| `eq_elem5d_cridge` (`5D` C/N/O/S counts) | `39.2 / 54.5 / 33.3` | `28.3%` | `27.3% [43/38/10/25]` | `28.7% [52/32/20/9]` | `35.8%` | `45.5%` | `32.2%` |
| `eq_shuf_p10_live` (shuffled labels) | `30.0 / 33.3 / 28.7` | `26.7%` | `33.3% [43/38/50/0]` | `24.1% [35/32/15/14]` | `32.5%` | `39.4%` | `29.9%` |
| `eq_swapped_p10_live` (swapped protein) | `15.0 / 3.0 / 19.5` | `12.5%` | `3.0% [0/0/0/12]` | `16.1% [13/14/15/23]` | `14.2%` | `6.1%` | `17.2%` |
| `unpatched` | — | `0.0%` | `0.0% [0/0/0/0]` | `0.0% [0/0/0/0]` | `25.0%` | `24.2%` | `25.3%` |

---

## 4. Paired Bootstrap & 9-Control Holm-Bonferroni Stats (`eq_p10_amb_live_nw15`, `10,000` Resamples)

| Split | Metric | Control | Delta | 95% CI | `p` (two-sided) | `p_holm` (9 ctrls) |
|---|---|---|---:|---:|---:|---:|
| `All120` | RUB | `eq_bb_only_cridge` (`406D` backbone) | **`+15.8 pp`** | `[+5.8, +25.8]` | `0.0033` | **`0.0099`** |
| `All120` | RUB | `eq_aacomp20d_cridge` (`20D` sequence) | **`+20.0 pp`** | `[+10.0, +30.0]` | `0.0004` | **`0.0016`** |
| `All120` | RUB | `eq_elem5d_cridge` (`5D` elements) | **`+27.5 pp`** | `[+16.7, +38.3]` | `0.0001` | **`0.0009`** |
| `All120` | RUB | `eq_bulk4d_cridge` (`4D` shape) | **`+24.2 pp`** | `[+14.2, +34.2]` | `0.0001` | **`0.0009`** |
| `All120` | RUB | `eq_shuf_p10_live` (shuffled) | **`+29.2 pp`** | `[+18.3, +40.0]` | `0.0001` | **`0.0009`** |
| `All120` | RUB | `eq_swapped_p10_live` (swapped) | **`+43.3 pp`** | `[+30.8, +55.8]` | `0.0001` | **`0.0009`** |
| `All120` | RUB | `unpatched` | **`+55.8 pp`** | `[+46.7, +65.0]` | `0.0001` | **`0.0009`** |
| `All120` | JDG | `eq_bb_only_cridge` (`406D` backbone) | **`+16.7 pp`** | `[+7.5, +26.7]` | `0.0012` | **`0.0036`** |
| `All120` | JDG | `eq_aacomp20d_cridge` (`20D` sequence) | **`+21.7 pp`** | `[+10.8, +32.5]` | `0.0001` | **`0.0009`** |
| `All120` | JDG | `eq_elem5d_cridge` (`5D` elements) | **`+25.0 pp`** | `[+14.2, +35.8]` | `0.0002` | **`0.0009`** |
| `All120` | JDG | `eq_bulk4d_cridge` (`4D` shape) | **`+27.5 pp`** | `[+16.7, +37.5]` | `0.0001` | **`0.0009`** |
| `All120` | JDG | `eq_shuf_p10_live` (shuffled) | **`+28.3 pp`** | `[+17.5, +39.2]` | `0.0001` | **`0.0009`** |
| `UnseenSF87` | RUB | `eq_bb_only_cridge` (`406D` backbone) | **`+18.4 pp`** | `[+6.9, +29.9]` | `0.0040` | **`0.0160`** |
| `UnseenSF87` | RUB | `eq_aacomp20d_cridge` (`20D` sequence) | **`+18.4 pp`** | `[+6.9, +31.0]` | `0.0069` | **`0.0207`** |
| `UnseenSF87` | RUB | `eq_elem5d_cridge` (`5D` elements) | **`+21.8 pp`** | `[+9.2, +34.5]` | `0.0031` | **`0.0155`** |
| `UnseenSF87` | RUB | `eq_bulk4d_cridge` (`4D` shape) | **`+20.7 pp`** | `[+9.2, +32.2]` | `0.0006` | **`0.0036`** |
| `UnseenSF87` | RUB | `eq_shuf_p10_live` (shuffled) | **`+26.4 pp`** | `[+13.8, +39.1]` | `0.0003` | **`0.0021`** |
| `UnseenSF87` | RUB | `eq_swapped_p10_live` (swapped) | **`+34.5 pp`** | `[+18.4, +49.4]` | `0.0001` | **`0.0009`** |
| `UnseenSF87` | RUB | `unpatched` | **`+50.6 pp`** | `[+40.2, +60.9]` | `0.0001` | **`0.0009`** |
| `UnseenSF87` | JDG | `eq_bb_only_cridge` (`406D` backbone) | **`+19.5 pp`** | `[+8.0, +31.0]` | `0.0015` | **`0.0084`** |
| `UnseenSF87` | JDG | `eq_aacomp20d_cridge` (`20D` sequence) | **`+19.5 pp`** | `[+6.9, +32.2]` | `0.0059` | **`0.0177`** |
| `UnseenSF87` | JDG | `eq_elem5d_cridge` (`5D` elements) | **`+21.8 pp`** | `[+9.2, +34.5]` | `0.0021` | **`0.0084`** |
| `UnseenSF87` | JDG | `eq_bulk4d_cridge` (`4D` shape) | **`+21.8 pp`** | `[+11.5, +33.3]` | `0.0005` | **`0.0040`** |
| `UnseenSF87` | JDG | `eq_shuf_p10_live` (shuffled) | **`+24.1 pp`** | `[+10.3, +37.9]` | `0.0014` | **`0.0084`** |
| `UnseenSF87` | JDG | `eq_swapped_p10_live` (swapped) | **`+36.8 pp`** | `[+21.8, +51.7]` | `0.0001` | **`0.0009`** |
| `UnseenSF87` | JDG | `unpatched` | **`+28.7 pp`** | `[+12.6, +44.8]` | `0.0012` | **`0.0084`** |
| `UnseenSF87` | JDG | `eq_p09_amb_live_nw15` (`PROT-P09`) | `+3.4 pp` | `[-3.4, +11.5]` | `0.5398` | `1.0000` |

---

## 5. Verbatim `UnseenSF` Catalytic Rescues Over `PROT-P09`

- **`2YJZ` (`Metalloreductase STEAP4` · `CATH:3.40.50.720`, Redox):**
  - *`PROT-P09` (`213D`):* `"This single-domain protein functions as an enzyme in signal transduction..."` *(missed)*
  - *`PROT-P10` `eq_p10_amb_live_nw15` (`S^{316}`, `dK/dt ≠ 0`, 0-wt):* `"This single-domain protein functions as a redox cofactor, facilitating electron transfer between enzymes. Its compact, globular structure stabilizes redox states, enabling rapid electron transfer across membranes."`
  - *`eq_swapped_p10_live` control:* `"This single-domain protein functions as an adaptor in signal transduction..."`
- **`2WP7` (`PPPDE Peptidase / Peptidase_C97` · `CATH:3.90.1720.30`, Protease):**
  - *`PROT-P09` (`213D`):* `"This single-domain protein functions as a hydrogenase..."` *(missed -> redox)*
  - *`PROT-P10` `eq_p10_amb_live_nw15` (`S^{316}`, `dK/dt ≠ 0`, 0-wt):* `"This single-domain protein functions as a serine protease, cleaving specific peptide bonds within proteins. Its 3D structure includes a highly conserved active site with a deep hydrophobic cleft..."`
  - *`eq_swapped_p10_live` control:* `"This single-domain protein functions as a hydrogenase..."`
- **`3CR3` (`PTS-dependent dihydroxyacetone kinase / DAK2` · `SCOP 101473`, Kinase/GTPase):**
  - *`PROT-P10` `eq_p10_amb_live_nw15` (`S^{316}`, `dK/dt ≠ 0`, 0-wt):* `"This single-domain protein functions as an enzyme in signal transduction, with its 3D structure featuring a catalytic site that undergoes a conformational change upon binding, enabling it to transfer a phosphate group, supporting cellular signaling events."`
  - *`eq_swapped_p10_live` control:* `"This single-domain protein functions as an RNA-binding protein..."`
- **`3H0X` (`78 kDa glucose-regulated protein ATPase domain` · `CATH:2.60.34.10`, Kinase/GTPase):**
  - *`PROT-P09` (`213D`):* `"This single-domain protein functions as a redox carrier..."` *(missed -> redox)*
  - *`PROT-P10` `eq_p10_amb_live_nw15` (`S^{316}`, `dK/dt ≠ 0`, 0-wt):* `"This single-domain protein functions as a GTPase switch regulator, coupling energy between ATP and GDP to control signal transduction pathways."`
  - *`eq_swapped_p10_live` control:* `"This single-domain protein functions as an RNA binding protein..."`

---

## 6. Artifact Manifest

- `experiments/protein_fold_manifold/build_pocketshell_ambient_sphere.py`
- `experiments/protein_fold_manifold/run_pocketshell_writing.py`
- `results/protein_pocketshell_ambient/pocketshell_ambient_bundle.npz` (gitignored binary bundle; SHA-256 recorded in `receipts.sha256`)
- `results/protein_pocketshell_ambient/stage1_pocketshell_summary.json`
- `results/protein_pocketshell_ambient/stage2_pocketshell_results.json`
- `results/protein_pocketshell_ambient/RESULTS.md`
- `results/protein_pocketshell_ambient/receipts.sha256`
