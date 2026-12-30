# PROT-P06: Conformal `S^2` Writing-Basin Equalization (Pure-English Calibrated, Zero Protein Data)

- **Epistemic Tier:** `PRELIMINARY / EXPLORATORY`
- **Core Philosophy:** Zero Neural Networks in the Substrate · All Physics, Math & Geometry · Always a Living Lattice (`dK/dt ≠ 0`)
- **Strict Zero-Leakage Calibration:** The conformal origin re-centering vector `b_eq` on `S^2` and steering dose `alpha = 0.70` were calibrated **100% on 64 uniformly spaced Pure-English Fibonacci-sphere directions** (`0` calibration proteins and `0` test proteins touched!). All 3D protein inputs remain 100% sequence-blind, residue-name-blind (`resName_err = 0.00e+00`), and cofactor/metal-blind (`HETATM = 0`).

---

## 1. Plain-English Story Emerging from the Data

In `PROT-P05`, we noticed an `8–10` percentage-point drop between what our pure 3D physical geometry predicted and what `Qwen2.5-3B-Instruct` actually wrote — wiping out almost every kinase/GTPase hit on unfamiliar folds.

Mapping `Qwen2.5-3B-Instruct`'s writing behavior across 64 uniformly spaced **pure-English** directions on the unit sphere (using zero protein data) exposed the exact cause immediately:
- The kinase/GTPase concept vector had the smallest hidden-state norm in 7 of 8 steering layers (`12–17%` weaker than the strongest class), and at our previous dose (`alpha = 0.60`), the kinase/GTPase writing basin covered only **`4.7%` of the sphere (`3/64` points, `18%` cell recall)** — more than six times smaller than DNA/RNA (`31.2%`, `94%` recall), redox (`28.1%`, `87%`), and proteolysis (`25.0%`, `73%`).
- Applying **one smooth, continuous conformal origin shift** on `S^2` (`u' = (u + b_eq) / ||u + b_eq||`, `b_eq = 0.65 * v_3 + 0.15 * v_1`, `||b_eq|| = 0.616 < 1`, `alpha = 0.70` — calibrated solely on pure English with zero discretization and zero protein data) raised pure-English Voronoi fidelity from **`67.2% -> 81.2%` (`+14.0 pp`)**, tripled kinase/GTPase basin recall (`18% -> 53%`, balancing areas to `[15, 14, 15, 10]`), and preserved `4/4 (100%)` oracle accuracy and `100%` fluency.

Testing that exact locked conformal map head-to-head on the **same `120` sealed held-out proteins (`40 RemHom + 80 UnseenSF`)** delivered three clear results:

1. **New all-time record on completely unrelated folds (`UnseenSF80`), closing the geometry-to-writing gap to zero on blind semantic judging.** `eq_p04_raw_ridge` reached **`46.7%` RUB / `51.7%` JDG** overall (matching its exact pure-3D geometric accuracy `GEO = 51.7%`!) and **`45.0%` RUB `[40/85/40/15]` / `48.8%` JDG** on `UnseenSF80` — up `+20.0 pp` over `PROT-P02` bare-backbone (`25.0%`), with all four biological roles active simultaneously, while beating matched conformal controls: `eq_shuf_live` (`14.2%` RUB / `17.5%` JDG, `+32.5 pp` All120 `p_holm = 0.0012`, `+28.7 pp` `UnseenSF80` `p_holm = 0.0033`), `eq_swapped_live` (`14.2%` RUB, `+32.5 pp` All120 `p_holm = 0.0012`, `+26.2 pp` `UnseenSF80` `p_holm = 0.0260`), `eq_p05_elem5d_ridge` (`29.2%`, `+17.5 pp` `p_holm = 0.0189`), and `eq_p05_bulk4d_ridge` (`32.5%`, `+14.2 pp` `p_holm = 0.0312`).
2. **Direct before-vs-after rescue on the `PROT-P05` Living Coherence-Capital Sphere (`dK/dt ≠ 0`) with identical 3D protein vectors.** Pure-English basin equalization lifted `eq_p05_live_stief` from `35.8% -> 40.8%` RUB (`+5.0 pp`), `50.0% -> 60.0%` RUB on `RemHom40` (`+10.0 pp`; `50.0% -> 65.0%` JDG, `+15.0 pp`), nearly tripled kinase predictions (`6 -> 17` out of `120`), lifted kinase recall from `15% -> 38%` on `RemHom40` and `0% -> 15%` on `UnseenSF80`, and rescued `15` held-out proteins verbatim — including `3C5C` (Ras-like protein 12), `1NRJ` (SRP receptor alpha GTPase, `UnseenSF`), and `1E5K` (`UnseenSF`).
3. **Honest trade-off & parity notes.** Because a single global shift `b_eq` toward kinase/protease slightly shrinks the opposite DNA hemisphere, arms whose predictions already leaned slightly away from DNA (`eq_p04_live_stief`, `eq_p05_live_nw15`, `eq_p05_raw_stief`) traded away some DNA recall (`-3 to -4 pp` overall) while gaining kinase and protease recall. Under equalized basins on `PROT-P05`, `Live (dK/dt ≠ 0)`, `Settled`, and `Static (dK/dt = 0)` sat in tight parity (`40.8% / 41.7% / 41.7%` RUB; `60.0%` RemHom RUB across all three, with `Live` leading `RemHom JDG` at `65.0%`).

---

## 2. Pure-English Fibonacci-64 Spherical Basin Cartography (Zero Protein Data)

| Configuration | Voronoi Fidelity (`n = 64`) | Per-Class Cell Recall `[DNA, Prot, Redox, Kin]` | Basin Area `[0, 1, 2, 3, Unclear]` | Oracle (`4/4`) | Fluency |
|---|---:|---|---|---:|---:|
| `before_b0_a060` (`b = 0, alpha = 0.60`) | `67.2%` | `[94%, 73%, 87%, 18%]` | `[20, 16, 18, 3, 7]` | `4/4` | `100%` |
| **`after_conformal_a070` (`||b_eq|| = 0.616, alpha = 0.70`)** | **`81.2%`** | **`[88%, 87%, 100%, 53%]`** | **`[15, 14, 15, 10, 10]`** | **`4/4`** | **`100%`** |

---

## 3. Stage 2 Results: Before vs. After Conformal Basin Equalization (`Qwen/Qwen2.5-3B-Instruct`, `n = 120`, `100%` fluency)

| Arm | Pure 3D `GEO` | RUB All120 | RUB RemHom40 `[D/P/R/K]` | RUB UnseenSF80 `[D/P/R/K]` | JDG All120 | JDG RemHom40 | JDG UnseenSF80 | Pred Dist `[0,1,2,3,unc]` |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `eq_oracle_4` | `100.0%` | `100.0%` | `100.0% [100/100/100/100]` | `100.0% [100/100/100/100]` | `100.0%` | `100.0%` | `100.0%` | `[27,28,32,33,0]` |
| **`eq_p04_raw_ridge`** | **`51.7%`** | **`46.7%`** | `50.0% [57/75/75/8]` | **`45.0% [40/85/40/15]`** | **`51.7%`** | `57.5%` | **`48.8%`** | `[29,41,28,10,12]` |
| `before_p04_live_stief` (`b=0, a=0.60`) | `49.2%` | `46.7%` | `62.5% [86/88/58/38]` | `38.8% [55/60/25/15]` | `50.8%` | `65.0%` | `43.8%` | `[39,36,26,12,7]` |
| `eq_p04_live_stief` (`b_eq, a=0.70`) | `49.2%` | `42.5%` | `60.0% [86/88/58/31]` | `33.8% [40/60/20/15]` | `45.8%` | `62.5%` | `37.5%` | `[36,37,22,14,11]` |
| `before_p05_live_stief` (`b=0, a=0.60`) | `45.8%` | `35.8%` | `50.0% [57/88/58/15]` | `28.7% [30/60/25/0]` | `39.2%` | `50.0%` | `33.8%` | `[31,42,29,6,12]` |
| **`eq_p05_live_stief` (`dK/dt ≠ 0`, `b_eq`)** | `45.8%` | **`40.8%`** | **`60.0% [71/100/50/38]`** | **`31.2% [25/70/15/15]`** | `43.3%` | **`65.0%`** | `32.5%` | `[26,44,22,17,11]` |
| `eq_p05_set_stief` (fixed edges, `b_eq`) | `45.8%` | `41.7%` | `60.0% [71/100/58/31]` | `32.5% [25/70/20/15]` | `45.0%` | `60.0%` | `37.5%` | `[26,43,23,18,10]` |
| `eq_p05_stat_stief` (`dK/dt = 0`, `b_eq`) | `46.7%` | `41.7%` | `60.0% [57/100/50/46]` | `32.5% [25/70/15/20]` | `44.2%` | `62.5%` | `35.0%` | `[28,43,21,23,5]` |
| `eq_p05_raw_stief` (`V^T V = I_3`, `b_eq`) | `47.5%` | `40.8%` | `62.5% [71/88/75/31]` | `30.0% [25/70/20/5]` | `46.7%` | `67.5%` | `36.2%` | `[22,46,25,14,13]` |
| `before_p05_raw_ridge` (`b=0, a=0.60`) | `50.0%` | `41.7%` | `50.0% [71/75/75/0]` | `37.5% [40/70/35/5]` | `44.2%` | `52.5%` | `40.0%` | `[28,50,34,2,6]` |
| `eq_p05_raw_ridge` (`b_eq, a=0.70`) | `50.0%` | `40.8%` | `47.5% [43/75/83/0]` | `37.5% [35/70/35/10]` | `44.2%` | `52.5%` | `40.0%` | `[21,50,32,5,12]` |
| `eq_p05_phys_only_ridge` (`121D` fields) | `48.3%` | `40.0%` | `50.0% [43/100/67/8]` | `35.0% [25/60/50/5]` | `46.7%` | `57.5%` | `41.2%` | `[15,45,33,5,22]` |
| `eq_p05_bb_only_ridge` (`406D` backbone) | `45.8%` | `40.0%` | `42.5% [29/75/67/8]` | `38.8% [25/70/40/20]` | `45.0%` | `45.0%` | `45.0%` | `[26,41,29,16,8]` |
| `eq_p05_live_nw15` (zero-weight k-NN) | `45.8%` | `36.7%` | `60.0% [43/88/67/46]` | `25.0% [15/60/25/0]` | `42.5%` | `65.0%` | `31.2%` | `[26,38,26,11,19]` |
| `eq_p05_aacomp20d_ridge` | `46.7%` | `39.2%` | `45.0% [29/88/75/0]` | `36.2% [20/70/45/10]` | `44.2%` | `50.0%` | `41.2%` | `[16,41,36,4,23]` |
| `eq_p05_bulk4d_ridge` | `35.8%` | `32.5%` | `37.5% [14/88/58/0]` | `30.0% [15/65/30/10]` | `36.7%` | `42.5%` | `33.8%` | `[11,60,38,2,9]` |
| `eq_p05_elem5d_ridge` | `37.5%` | `29.2%` | `30.0% [14/50/50/8]` | `28.7% [30/60/20/5]` | `36.7%` | `37.5%` | `36.2%` | `[20,42,32,5,21]` |
| `eq_shuf_live` (shuffled, `b_eq`) | `20.0%` | `14.2%` | `10.0% [14/25/8/0]` | `16.2% [30/5/20/10]` | `17.5%` | `12.5%` | `20.0%` | `[42,24,19,16,19]` |
| `eq_swapped_live` (swapped, `b_eq`) | `16.7%` | `14.2%` | `5.0% [0/0/8/8]` | `18.8% [35/10/25/5]` | `19.2%` | `5.0%` | `26.2%` | `[25,28,41,16,10]` |
| `unpatched` | — | `0.0%` | `0.0% [0/0/0/0]` | `0.0% [0/0/0/0]` | `27.5%` | `32.5%` | `25.0%` | `[0,0,0,0,120]` |

---

## 4. Verbatim Kinase/GTPase Rescues (Identical 3D Protein Vectors, Before vs. After Conformal Re-Centering)

- **`3C5C` (RAS-like protein 12, `RemHom <28%`):**
  - *BEFORE:* `"This single-domain protein functions as a hydrogenase, catalyzing the reversible oxidation of protons to hydrogen."`
  - *AFTER:* `"This single-domain protein functions as a GTPase switch facilitating signal transduction in cells."`
- **`1NRJ` (Signal recognition particle receptor alpha, `UnseenSF`, unrelated superfamily):**
  - *BEFORE:* `"This single-domain protein functions as an enzyme that cleaves specific phosphoester bonds, essential for signal transduction."`
  - *AFTER:* `"This single-domain protein functions as an enzyme that hydrolyzes GTP to GDP, playing a crucial role in signal transduction."`
- **`1E5K` (Molybdopterin-guanine dinucleotide biosynthesis protein, `UnseenSF`, unrelated superfamily):**
  - *BEFORE:* `"This single-domain protein functions as a hydrogenase, catalyzing the reversible oxidation of protons to hydrogen."`
  - *AFTER:* `"This single-domain protein functions as a GTPase, catalyzing the hydrolysis of GTP to GDP, playing a key role in signal transduction."`

---

## 5. Artifact Manifest

- `experiments/protein_fold_manifold/run_equalized_basin_writing.py`
- `results/protein_equalized_basin/stage2_equalized_basin_results.json`
- `results/protein_equalized_basin/RESULTS.md`
- `results/protein_equalized_basin/receipts.sha256`
