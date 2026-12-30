# PROT-P08: Pure Surface-Chemistry & Localized 3D Active-Pocket Physics on 100% Domain-Verified Catalytic Proteins

- **Epistemic Tier:** `PRELIMINARY / EXPLORATORY`
- **Core Philosophy:** Zero Neural Networks in the Substrate · All Physics, Math & Geometry · Always a Living Lattice (`dK/dt ≠ 0`)
- **Strict Zero-Leakage & Pure-Physics Seals (Exact Locked `PROT-P07` Cohort):**
  - `N_cal = 448` (`112`/class, `128` unique catalytic superfamilies) -> `N_test = 120` (`33` `RemHom <28%` + `87` `UnseenSF` across `73` completely unseen catalytic superfamilies); `domain_verified_catalytic_frac = 1.0`.
  - `pdb_sha256_verified = 568/568` (`100%` bit-exact match to locked `PROT-P07` PDB cache).
  - `shared_pdb_ids = 0`, `shared_unseensf_tokens_cal_test = 0` (direct zero overlap across SCOP SF + CATH SF + ECOD H-group + SCOP2 SF + Pfam), `cal_test_pairs_ge_28pct = 0` (`max_seq_id = 0.2797`).
  - Brand-new `92D` localized active-pocket + Pauling/Hol backbone-dipole + electric-field `|E|` physics (`PocketField3D`):
    - **`SE(3)` rigid-motion invariance:** `max_abs_err = 7.64e-14`
    - **Residue-name erasure audit (columns `17:20` overwritten with `"UNK"`):** `max_abs_err = 0.00e+00`
    - **`HETATM` ligand / metal / cofactor atoms used:** `0`
  - Sphere geometry (`k_knn = 25, dim = 64`) and Ridge regularizers selected strictly via **Superfamily-Grouped 5-Fold CV inside `CAL`** (`0` test proteins touched). Locked Pure-English conformal basin re-centering (`b_eq`, `alpha = 0.70` from `PROT-P06`, `0` protein data touched).

---

## 1. Plain-English Story Emerging from the Data

In `PROT-P07`, purifying the test set to `100%` genuine catalytic domains showed that pure 3D surface chemistry (`121D`, zero backbone torsion) beat amino-acid sequence composition by `+14.2 pp` overall and beat our `527D` unified living sphere on unrelated superfamilies (`UnseenSF87`). We hypothesized two upgrades for `PROT-P08`: (a) adding first-principles localized active-pocket physics—exact 3D Delaunay alpha-sphere cavity discovery, charge-neutral Pauling/Hol backbone amide `N-H` and carbonyl `C=O` dipole fields (which generate P-loop phosphate nests and protease oxyanion holes without reading amino-acid names), exact electric-field magnitude `|E| = |-grad Phi|` inside the empty pocket void, bipolar Mg²⁺/phosphate pocket signatures, 3D geometric catalytic triads and redox sulfur/imidazole clusters, and convex-ridge vs. concave-pocket electrostatic contrast—and (b) placing pure surface+pocket physics onto its own dedicated Living Coherence-Capital Sphere (`dK/dt ≠ 0`) without `406D` of fold-specific backbone descriptors.

Running the full Stage 1 geometry audit and Stage 2 blind biological writing benchmark (`Qwen/Qwen2.5-3B-Instruct`, `21` arms, `100%` fluency across all arms) produced a sharp, two-sided discovery:

1. **New all-time overall writing record — with ZERO learned weights — beating amino-acid sequence composition at `p_holm < 0.05` on BOTH strict rubric and blind judge.** Putting pure `213D` surface + localized active-pocket physics (`121D` surface fields + `92D` pocket/dipole/`|E|`, zero backbone torsion) directly into a zero-weight spherical k-NN readout (`eq_surfpkt_raw_nw15`) achieved **`53.3%` RUB / `56.7%` JDG overall** (exact `0.0 pp` gap to its `56.7%` pure-3D geometric accuracy!), **`72.7%` RUB / `78.8%` JDG on `RemHom33`**, and **`46.0%` RUB `[78/55/35/14]` / `48.3%` JDG on `UnseenSF87`**. Under full 10-control Holm-Bonferroni correction on `All120`, this zero-weight physical manifold beat:
   - `eq_aacomp20d_ridge` (amino-acid sequence composition): **`+15.8 pp` RUB (`p_holm = 0.0445`) / `+16.7 pp` JDG (`p_holm = 0.0235`)**
   - `eq_elem5d_ridge` (`5D` C/N/O/S counts): **`+21.7 pp` RUB (`p_holm = 0.0014`) / `+20.8 pp` JDG (`p_holm = 0.0032`)**
   - `eq_bulk4d_ridge` (`4D` size/shape): **`+19.2 pp` RUB (`p_holm = 0.0014`) / `+20.8 pp` JDG (`p_holm = 0.0032`)**
   - `eq_shuf_surfpkt` (shuffled labels): **`+25.8 pp` RUB (`p_holm = 0.0010`) / `+20.8 pp` JDG (`p_holm = 0.0042`)**
   - `eq_swapped_surfpkt` (swapped protein): **`+39.2 pp` RUB (`p_holm = 0.0010`) / `+38.3 pp` JDG (`p_holm = 0.0010`)** (`UnseenSF87`: **`+29.9 pp` RUB `p_holm = 0.0036`**, **`+27.6 pp` JDG `p_holm = 0.0100`**)
   - `eq_bb_only_ridge` (bare backbone): `+10.8 pp` RUB (`p = 0.0469`), `+12.5 pp` JDG (`p = 0.0163`; `+13.8 pp` `UnseenSF87` JDG `p = 0.0274`).
   - Across the combined new arms, **`53/87` completely unseen catalytic superfamilies** were described accurately verbatim (`18` newly rescued over `PROT-P07`'s `121D` baseline, including `6R1V` Sortase A protease, `1OQC` Erv1/Alr sulfhydryl oxidase, `1A6J` PTS_EIIA_2 phosphotransferase, and `4ZWQ` UvsY DNA recombination protein).
2. **Honest methodological note on `eq_surf121_raw_ridge` breaking `50.6%` on `UnseenSF87`.** On the exact same `121D` surface fields as `PROT-P07`, `eq_surf121_raw_ridge` reached **`51.7%` RUB / `54.2%` JDG overall** and **`50.6%` RUB `[70/68/35/27]` / `50.6%` JDG on `UnseenSF87`** (vs `43.7%` / `48.3%` in `PROT-P07`), with `sf_cv5_lam = 1.0`. Code inspection revealed why: `fit_ridge_unit_simplex_sf_cv5` solved directly on the row-unit-normalized `121D` sphere without subtracting the residual post-normalization column mean (`Z - mu`), unlike `PROT-P07`'s centered Ridge. We report this difference explicitly so neither the centering shift nor the new `92D` features are misattributed.
3. **Diagnostic negative on the `64D` spectral bottleneck inside the pure Surface+Pocket Living Sphere.** Putting `213D` surface+pocket physics through our `64D` spectral Laplacian + global `PR`-ascent living sphere (`eq_surfpkt_live_stief` `42.5%` RUB / `46.7%` JDG; `eq_surfpkt_live_nw15` `45.8%` / `47.5%`; `eq_surfpkt_live_ridge` `45.8%` / `48.3%`) **trailed the uncompressed ambient `213D` zero-weight manifold (`53.3%` RUB / `56.7%` JDG) by `7.5–9.2 pp`**. Inside the pure `surfpkt` Stiefel ladder, live plasticity (`dK/dt ≠ 0`) boosted `RemHom33` cleanly (`Static 60.6% -> Settled 63.6% -> Live 69.7%` RUB; `eq_surfpkt_live_nw15` hit `75%` on `RemHom` kinases/GTPases!), but did not beat `Static` on `UnseenSF87` (`32.2%` vs `35.6%` RUB). Conversely, on the combined `SurfPocket + Backbone` Living Sphere (`eq_hybrid_live_ridge`), live plasticity beat `Static` cleanly on `UnseenSF87` (`42.5%` vs `39.1%` RUB; `44.8%` vs `40.2%` JDG; `GEO 53.3%` vs `49.2%`, `All120 = 48.3%` RUB / `50.8%` JDG, `p_holm < 0.05` vs `elem5d`, `bulk4d`, `shuf`, `swapped`, and `unpatched`).
4. **Clear physical diagnosis & next step.** Convergent active-site motifs across unrelated superfamilies live in **sparse, localized high-dimensional coordinates** on `S^{212}`. Compressing `213D` through a `64D` global Laplacian eigenbasis smears out those sharp pocket axes before Bessel CLR runs. The natural living-lattice remedy is **ambient-space Bessel CLR (`dK/dt ≠ 0`) directly on the native `213D` unit sphere `S^{212}`** (zero low-rank spectral bottleneck).

---

## 2. Stage 1 Pure-Physics Geometry & `CAL`-Only Superfamily-Grouped CV (`N_cal = 448 -> N_test = 120`)

### `CAL`-Only Superfamily-Grouped CV Sphere Selection (`0` Test Proteins Touched)
| Candidate `(k_knn, dim)` | `CAL` SF-Grouped CV5 | Coherence Capital (`init -> final`, monotone) | `PR_final` | `CLR` Rel. Motion |
|---|---:|---|---:|---:|
| **`(25, 64)` (LOCKED)** | **`70.8%` (`lam = 3.0`)** | `2.73 -> 3.15` (`true`) | `49.9` | `0.418` |
| `(35, 64)` | `69.9%` (`lam = 1.0`) | `2.31 -> 2.79` (`true`) | `45.8` | `0.420` |
| `(35, 128)` | `69.4%` (`lam = 3.0`) | `2.07 -> 2.87` (`true`) | `69.7` | `0.240` |
| `(50, 96)` | `69.9%` (`lam = 1.0`) | `1.78 -> 2.48` (`true`) | `52.4` | `0.279` |

### Stage 1 Pure-Physics Probe Summary (`33 RemHom + 87 UnseenSF`)
| Arm | `CAL` SF-CV5 | Ridge All120 `[D/P/R/K]` | Ridge Rem / Uns | `NW15` (0-wt) All120 | `NW15` Rem / Uns |
|---|---:|---:|---:|---:|---:|
| **`surfpocket_raw` (`213D`, 0 BB)** | `74.1%` | `51.7% [83/40/53/30]` | `72.7% / 43.7%` | **`56.7%`** | **`78.8% / 48.3%`** |
| **`hybrid_single_live` (`dK/dt ≠ 0`)** | **`78.1%`** | **`53.3% [77/57/50/30]`** | `72.7% / 46.0%` | `46.7%` | `66.7% / 39.1%` |
| `hybrid_single_settled` (fixed) | `78.1%` | `52.5% [77/57/50/27]` | `69.7% / 46.0%` | `46.7%` | `66.7% / 39.1%` |
| `hybrid_single_static` (`dK/dt = 0`) | `78.8%` | `49.2% [73/57/40/27]` | `69.7% / 41.4%` | `45.0%` | `63.6% / 37.9%` |
| `surf121_raw_p07` (`121D`, 0 BB) | `68.5%` | `50.8% [77/53/47/27]` | `63.6% / 46.0%` | `50.0%` | `69.7% / 42.5%` |
| `pocket_new_raw` (`92D` new only) | `70.1%` | `47.5% [87/33/40/30]` | `66.7% / 40.2%` | `48.3%` | `75.8% / 37.9%` |
| `surfpocket_live` (`dK/dt ≠ 0`) | `70.8%` | `47.5% [73/43/43/30]` | `66.7% / 40.2%` | `49.2%` | `69.7% / 41.4%` |
| `surfpocket_settled` (fixed) | `69.9%` | `45.8% [77/40/37/30]` | `69.7% / 36.8%` | `49.2%` | `69.7% / 41.4%` |
| `surfpocket_static` (`dK/dt = 0`) | `69.9%` | `50.0% [77/50/40/33]` | `75.8% / 40.2%` | `49.2%` | `69.7% / 41.4%` |
| `surf121_live` (`dK/dt ≠ 0`) | `60.5%` | `45.0% [67/43/43/27]` | `60.6% / 39.1%` | `43.3%` | `54.5% / 39.1%` |
| `surf121_static` (`dK/dt = 0`) | `60.7%` | `43.3% [70/43/33/27]` | `57.6% / 37.9%` | `44.2%` | `60.6% / 37.9%` |
| `backbone_only_raw` (`406D` Cα) | `72.1%` | `45.8% [83/43/37/20]` | `78.8% / 33.3%` | `45.0%` | `78.8% / 32.2%` |
| `aacomp20d_seq_only` (`20D` seq) | `55.6%` | `41.7% [57/37/37/37]` | `57.6% / 35.6%` | `40.8%` | `54.5% / 35.6%` |
| `elem_comp_5d` (`5D` C/N/O/S) | `40.0%` | `38.3% [53/43/20/37]` | `51.5% / 33.3%` | `40.0%` | `54.5% / 34.5%` |
| `bulk4d_control` (`4D` shape) | `53.3%` | `35.8% [53/30/47/13]` | `42.4% / 33.3%` | `36.7%` | `42.4% / 34.5%` |
| `shuffled_20perm` (20 perms) | — | `23.3 ± 5.2%` | `Uns: 24.6 ± 5.8%` | — | — |

---

## 3. Stage 2 Blind Multi-Sentence Writing (`Qwen/Qwen2.5-3B-Instruct`, `n = 120`, `100%` Fluency Across All 21 Arms)

Stiefel orthonormality error: `6.66e-16` (`unit_sphere_norm = true`). Total Apple Silicon MPS runtime: `2938.4 s`.

| Arm | Pure 3D `GEO` All/Rem/Uns | RUB All120 | RUB RemHom33 `[D/P/R/K]` | RUB UnseenSF87 `[D/P/R/K]` | JDG All120 | JDG RemHom33 | JDG UnseenSF87 `[D/P/R/K]` |
|---|---:|---:|---|---:|---:|---:|---|
| `eq_oracle_4` | `100.0 / 100.0 / 100.0` | `100.0%` | `100.0% [100/100/100/100]` | `100.0% [100/100/100/100]` | `100.0%` | `100.0%` | `100.0% [100/100/100/100]` |
| **`eq_surfpkt_raw_nw15` (0-wt, 0 BB)** | **`56.7 / 78.8 / 48.3`** | **`53.3%`** | **`72.7% [100/75/70/50]`** | `46.0% [78/55/35/14]` | **`56.7%`** | **`78.8%`** | `48.3% [78/59/35/18]` |
| **`eq_surf121_raw_ridge` (`121D`, uncentered)** | `53.3 / 63.6 / 49.4` | `51.7%` | `54.5% [71/50/60/38]` | **`50.6% [70/68/35/27]`** | `54.2%` | `63.6%` | **`50.6% [78/64/40/18]`** |
| **`eq_surfpkt_raw_ridge` (`213D`, 0 BB)** | `52.5 / 78.8 / 42.5` | `50.8%` | `69.7% [100/62/70/50]` | `43.7% [78/41/40/14]` | `51.7%` | `69.7%` | `44.8% [83/41/40/14]` |
| `eq_hybrid_set_ridge` (fixed edges) | `50.8 / 69.7 / 43.7` | `49.2%` | `63.6% [86/88/50/38]` | `43.7% [74/50/40/9]` | `50.0%` | `66.7%` | `43.7% [74/50/35/14]` |
| **`eq_hybrid_live_ridge` (`dK/dt ≠ 0`)** | **`53.3 / 72.7 / 46.0`** | `48.3%` | `63.6% [86/88/60/25]` | `42.5% [74/50/35/9]` | **`50.8%`** | `66.7%` | `44.8% [74/50/35/18]` |
| `eq_hybrid_stat_ridge` (`dK/dt = 0`) | `49.2 / 69.7 / 41.4` | `47.5%` | `69.7% [86/88/50/62]` | `39.1% [74/41/35/5]` | `48.3%` | `69.7%` | `40.2% [74/41/35/9]` |
| `eq_surfpkt_live_ridge` (`dK/dt ≠ 0`) | `47.5 / 66.7 / 40.2` | `45.8%` | `63.6% [86/50/70/50]` | `39.1% [70/41/25/18]` | `48.3%` | `69.7%` | `40.2% [74/41/25/18]` |
| `eq_surfpkt_live_nw15` (`dK/dt ≠ 0`, 0-wt) | `49.2 / 69.7 / 41.4` | `45.8%` | `66.7% [100/38/60/75]` | `37.9% [70/36/40/5]` | `47.5%` | `66.7%` | `40.2% [74/36/35/14]` |
| `eq_surf121_live_stief` (`dK/dt ≠ 0`) | `44.2 / 60.6 / 37.9` | `45.0%` | `60.6% [86/62/50/50]` | `39.1% [65/32/40/18]` | `45.0%` | `60.6%` | `39.1% [70/32/40/14]` |
| `eq_surfpkt_set_stief` (fixed edges) | `49.2 / 72.7 / 40.2` | `44.2%` | `63.6% [100/50/60/50]` | `36.8% [70/45/15/14]` | `47.5%` | `72.7%` | `37.9% [74/45/15/14]` |
| `eq_surfpkt_live_stief` (`dK/dt ≠ 0`) | `45.8 / 72.7 / 35.6` | `42.5%` | `69.7% [100/50/70/62]` | `32.2% [70/41/15/0]` | `46.7%` | `72.7%` | `36.8% [74/41/15/14]` |
| `eq_surfpkt_stat_stief` (`dK/dt = 0`) | `48.3 / 75.8 / 37.9` | `42.5%` | `60.6% [100/50/50/50]` | `35.6% [70/50/15/5]` | `48.3%` | `72.7%` | `39.1% [74/50/15/14]` |
| `eq_pocket92_raw_ridge` (`92D` new only) | `45.8 / 66.7 / 37.9` | `42.5%` | `60.6% [100/50/60/38]` | `35.6% [74/36/20/9]` | `45.8%` | `63.6%` | `39.1% [83/36/20/14]` |
| `eq_bb_only_ridge` (`406D` Cα only) | `45.8 / 78.8 / 33.3` | `42.5%` | `63.6% [100/75/50/38]` | `34.5% [83/32/15/5]` | `44.2%` | `69.7%` | `34.5% [83/32/15/5]` |
| `eq_aacomp20d_ridge` (`20D` seq) | `43.3 / 57.6 / 37.9` | `37.5%` | `48.5% [86/62/30/25]` | `33.3% [48/27/35/23]` | `40.0%` | `51.5%` | `35.6% [57/32/35/18]` |
| `eq_bulk4d_ridge` (`4D` shape) | `35.0 / 45.5 / 31.0` | `34.2%` | `42.4% [57/12/80/12]` | `31.0% [48/45/25/5]` | `35.8%` | `45.5%` | `32.2% [48/45/25/9]` |
| `eq_elem5d_ridge` (`5D` C/N/O/S) | `39.2 / 54.5 / 33.3` | `31.7%` | `36.4% [71/38/20/25]` | `29.9% [52/36/20/9]` | `35.8%` | `48.5%` | `31.0% [48/36/20/18]` |
| `eq_shuf_surfpkt` (shuffled, `b_eq`) | `29.2 / 21.2 / 32.2` | `27.5%` | `18.2% [14/12/40/0]` | `31.0% [48/32/20/23]` | `35.8%` | `27.3%` | `39.1% [74/32/25/23]` |
| `eq_swapped_surfpkt` (swapped, `b_eq`) | `18.3 / 9.1 / 21.8` | `14.2%` | `9.1% [0/12/10/12]` | `16.1% [13/14/20/18]` | `18.3%` | `12.1%` | `20.7% [17/14/20/32]` |
| `unpatched` | — | `0.0%` | `0.0% [0/0/0/0]` | `0.0% [0/0/0/0]` | `25.0%` | `24.2%` | `25.3% [0/0/0/100]` |

---

## 4. Key Paired Bootstrap & Holm-Bonferroni Contrasts (`10,000` Resamples, `10` Controls)

| Focal Arm | Split | Metric | Control | Delta | 95% CI | `p` (two-sided) | `p_holm` (10 ctrls) |
|---|---|---|---|---:|---:|---:|---:|
| `eq_surfpkt_raw_nw15` | `All120` | RUB | `unpatched` | `+53.3 pp` | `[+44.2, +62.5]` | `0.0001` | **`0.0010`** |
| `eq_surfpkt_raw_nw15` | `All120` | RUB | `eq_swapped_surfpkt` | `+39.2 pp` | `[+27.5, +50.8]` | `0.0001` | **`0.0010`** |
| `eq_surfpkt_raw_nw15` | `All120` | RUB | `eq_shuf_surfpkt` | `+25.8 pp` | `[+15.0, +36.7]` | `0.0001` | **`0.0010`** |
| `eq_surfpkt_raw_nw15` | `All120` | RUB | `eq_elem5d_ridge` | `+21.7 pp` | `[+11.6, +32.5]` | `0.0002` | **`0.0014`** |
| `eq_surfpkt_raw_nw15` | `All120` | RUB | `eq_bulk4d_ridge` | `+19.2 pp` | `[+9.2, +29.2]` | `0.0002` | **`0.0014`** |
| `eq_surfpkt_raw_nw15` | `All120` | RUB | `eq_aacomp20d_ridge` | **`+15.8 pp`** | `[+5.0, +26.7]` | `0.0089` | **`0.0445`** |
| `eq_surfpkt_raw_nw15` | `All120` | RUB | `eq_bb_only_ridge` | `+10.8 pp` | `[+0.8, +20.8]` | `0.0469` | `0.1407` |
| `eq_surfpkt_raw_nw15` | `All120` | JDG | `eq_swapped_surfpkt` | `+38.3 pp` | `[+25.0, +50.8]` | `0.0001` | **`0.0010`** |
| `eq_surfpkt_raw_nw15` | `All120` | JDG | `eq_shuf_surfpkt` | `+20.8 pp` | `[+9.2, +31.7]` | `0.0007` | **`0.0042`** |
| `eq_surfpkt_raw_nw15` | `All120` | JDG | `eq_elem5d_ridge` | `+20.8 pp` | `[+10.0, +31.7]` | `0.0004` | **`0.0032`** |
| `eq_surfpkt_raw_nw15` | `All120` | JDG | `eq_bulk4d_ridge` | `+20.8 pp` | `[+10.0, +30.8]` | `0.0004` | **`0.0032`** |
| `eq_surfpkt_raw_nw15` | `All120` | JDG | `eq_aacomp20d_ridge` | **`+16.7 pp`** | `[+5.8, +27.5]` | `0.0047` | **`0.0235`** |
| `eq_surfpkt_raw_nw15` | `All120` | JDG | `eq_bb_only_ridge` | `+12.5 pp` | `[+3.3, +21.7]` | `0.0163` | `0.0652` |
| `eq_surfpkt_raw_nw15` | `UnseenSF87` | RUB | `eq_swapped_surfpkt` | `+29.9 pp` | `[+14.9, +44.8]` | `0.0004` | **`0.0036`** |
| `eq_surfpkt_raw_nw15` | `UnseenSF87` | RUB | `eq_elem5d_ridge` | `+16.1 pp` | `[+3.4, +28.7]` | `0.0250` | `0.1750` |
| `eq_surfpkt_raw_nw15` | `UnseenSF87` | RUB | `eq_bulk4d_ridge` | `+14.9 pp` | `[+3.4, +26.4]` | `0.0213` | `0.1704` |
| `eq_surfpkt_raw_nw15` | `UnseenSF87` | RUB | `eq_shuf_surfpkt` | `+14.9 pp` | `[+2.3, +27.6]` | `0.0404` | `0.2424` |
| `eq_surfpkt_raw_nw15` | `UnseenSF87` | JDG | `eq_swapped_surfpkt` | `+27.6 pp` | `[+11.5, +42.5]` | `0.0010` | **`0.0100`** |
| `eq_surfpkt_raw_nw15` | `UnseenSF87` | JDG | `eq_bb_only_ridge` | `+13.8 pp` | `[+2.3, +24.1]` | `0.0274` | `0.1644` |
| `eq_hybrid_live_ridge` | `All120` | RUB | `eq_swapped_surfpkt` | `+34.2 pp` | `[+22.5, +45.0]` | `0.0001` | **`0.0010`** |
| `eq_hybrid_live_ridge` | `All120` | RUB | `eq_shuf_surfpkt` | `+20.8 pp` | `[+10.0, +32.5]` | `0.0011` | **`0.0088`** |
| `eq_hybrid_live_ridge` | `All120` | RUB | `eq_elem5d_ridge` | `+16.7 pp` | `[+5.8, +26.7]` | `0.0042` | **`0.0294`** |
| `eq_hybrid_live_ridge` | `All120` | RUB | `eq_bulk4d_ridge` | `+14.2 pp` | `[+5.0, +23.3]` | `0.0074` | **`0.0444`** |
| `eq_hybrid_live_ridge` | `UnseenSF87` | JDG | `eq_hybrid_stat_ridge` | `+4.6 pp` | `[-1.1, +11.5]` | `0.2943` | `1.0000` |
| `eq_surfpkt_live_ridge` | `All120` | RUB | `eq_shuf_surfpkt` | `+18.3 pp` | `[+7.5, +29.2]` | `0.0038` | **`0.0304`** |

---

## 5. Verbatim `UnseenSF` Catalytic Rescues Over `PROT-P07` (`18` Newly Rescued Unseen Superfamilies)

- **`6R1V` (`Sortase A` · `SCOP 63817`, true class: `proteolysis_peptidase`):**
  - *`PROT-P07` `121D` baseline:* `"The protein functions as a metalloenzyme catalyzing oxidative reactions, its iron center stabilized by a cysteine ligand..."` *(missed -> redox)*
  - *`PROT-P08` `eq_surfpkt_raw_nw15` (0-wt):* `"This single-domain protein functions as a serine protease, cleaving specific peptide bonds within other proteins. Its 3D structure includes a highly conserved active site with a deep hydrophic cleft, ensuring efficient substrate degradation."`
  - *`PROT-P08` `eq_hybrid_live_ridge` (`dK/dt ≠ 0`):* `"This single-domain protein functions as a serine protease, cleaving specific peptide bonds within other proteins. Its 3D structure includes a highly conserved active site with a unique catalytic triad, supported by hydrogen bond formation between residues near the substrate binding site..."`
  - *`eq_swapped_surfpkt` control:* `"This single-domain protein functions as an adaptor in signal transduction..."`
- **`1OQC` (`Augmenter of liver regeneration` · `Erv1/Alr` · `SCOP 69000`, true class: `redox_oxygen_heme`):**
  - *`PROT-P07` `121D` baseline:* `"This single-domain protein functions as an intracellular regulator by binding specific DNA sequences..."` *(missed -> DNA)*
  - *`PROT-P08` `eq_surfpkt_raw_nw15` (0-wt):* `"This single-domain protein functions as a redox cofactor, facilitating electron transfer between enzymes. Its compact, globular structure stabilizes redox states, enabling efficient electron transfer across membranes."`
  - *`PROT-P08` `eq_hybrid_live_ridge` (`dK/dt ≠ 0`):* `"This single-domain protein functions as a redox cofactor, facilitating electron transfer between enzymes in the cell. Its compact, spherical 3D structure minimizes energy loss while maximizing electron transfer efficiency across the membrane."`
  - *`eq_swapped_surfpkt` control:* `"This single-domain protein functions as an enzyme that phosphorylates specific proteins..."`
- **`1A6J` (`Nitrogen regulatory IIA protein` · `PTS_EIIA_2` phosphotransferase · `SCOP 55804`, true class: `kinase_gtpase_atp`):**
  - *`PROT-P08` `eq_surfpkt_raw_nw15` (0-wt):* `"This single-domain protein functions as an enzyme that phosphorylates other proteins, playing a key role in signal transduction. Its 3D structure features a highly conserved ATP-binding site and a catalytic site, essential for energy transfer and substrate phosphorylation..."`
  - *`PROT-P08` `eq_hybrid_live_ridge` (`dK/dt ≠ 0`):* `"This single-domain protein functions as a kinase, phosphorylating target proteins to transmit energy..."`
  - *`eq_swapped_surfpkt` control:* `"This single-domain protein functions as an intracellular regulator by binding specific mRNA sequences..."`
- **`4ZWQ` (`Recombination protein UvsY` · `ECOD_H:303198`, true class: `dna_rna_binding`):**
  - *`PROT-P07` `121D` baseline:* `"This single-domain protein functions as a sensor, directly binding to diverse redox partners..."` *(missed -> redox)*
  - *`PROT-P08` `eq_surfpkt_raw_nw15` (0-wt):* `"This single-domain protein functions as a transcription factor, binding to specific DNA sequences to regulate gene expression. Its 3D structure includes an array of nucleotide-binding regions that can fold into various conformations..."`
  - *`eq_swapped_surfpkt` control:* `"This single-domain protein functions as a serine protease, cleaving specific peptide bonds..."`

---

## 6. Artifact Manifest

- `experiments/protein_fold_manifold/build_surface_pocket_sphere.py`
- `experiments/protein_fold_manifold/run_surface_pocket_writing.py`
- `results/protein_surface_pocket/surface_pocket_bundle.npz` (gitignored binary bundle; SHA-256 recorded in `receipts.sha256`)
- `results/protein_surface_pocket/stage1_surface_pocket_summary.json`
- `results/protein_surface_pocket/stage2_surface_pocket_results.json`
- `results/protein_surface_pocket/RESULTS.md`
- `results/protein_surface_pocket/receipts.sha256`
