# M3D-21 (`cavity01`) — Onsager Cavity Driven Living Pauli-Screened Lattice Across Three Untouched Chemical Domains: Audited Results

## Story Emerging from the Data

We tested whether a living chemical network — one allowed to continuously reshape how strongly it listens to ten different physical and structural views of molecules, plus its own damping stiffness, in response to whatever external environment it is placed in — could improve out-of-family predictions and seamlessly adapt when its environment switched, across three fresh chemical domains kept completely separate from earlier studies.

The formal outcome is an honest negative across all five preregistered hurdles: four came back null, and one historical baseline comparison was invalidated because an older sparse graph representation collapsed below the full dimensionality the test required.

What makes the outcome genuinely illuminating is *how* the living system behaved mechanically. In every single environment, the network reliably discovered the physical language of that task on its own — concentrating on polar and hydrogen-bonding features when predicting how molecules dissolve in water, shifting heavily toward molecular flexibility and water-versus-oil balance when distinguishing solids from liquids (and matching appearance text), and autonomously rediscovering the pharmacophore-fingerprint mix when predicting pharmaceutical drug language. On dissolving in water, that living adaptation swept every single static, frozen, shuffled, and smoothness-only control. Yet when the exact same system faced melting point on that same small, narrow reference library, its self-reorganization actually hurt out-of-family predictions compared to simpler fixed-mix controls. Remarkably, during the environment-switching test, starting from the simpler water-adapted wiring predicted melting points *better* on unfamiliar chemicals than adapting specifically to melting point — and as the living lattice gradually pulled away from those broad physical descriptors toward melting-point-specific fingerprint channels on the small reference group, its out-of-family melting accuracy steadily worsened. Meanwhile, on solid-versus-liquid phase, simple stiffness tuning alone captured almost all of the gain over a frozen uniform lattice; and on drug language, the living lattice rose to a three-way tie for first among scorable chemistry methods and beat stiffness-only controls cleanly, yet could not reliably separate from a one-shot frozen-gradient shortcut or our hand-crafted fingerprint benchmark (and reversed under an alternative language encoder).

Taken together, the physics tells a crisp, actionable story: optimizing an internal leave-one-out cavity objective genuinely drives environment-specific self-organization, but unconstrained adaptation over ten chemical channels is vulnerable to overfitting narrow reference collections when out-of-family structure changes sharply. The clearest next experiment is to test controlled, broader multi-family reference baths alongside a smooth physical complexity prior (or separate channel-composition vs. stiffness mechanisms cleanly) so the living lattice only abandons broad physical descriptors when cross-family evidence truly supports specializing.

---

## Technical Details & Receipts

- **Evidence Tier:** **`PRELIMINARY / EXPLORATORY`** (`PROVEN (Lean 4)` applies strictly to the `9/9` closed-form theorems in `lean/DrivenPauliLattice.lean`, not to empirical transfer or numerical implementation).
- **Confirmatory Verdict:** **`0/5` preregistered Holm-5 gates passed** (`4 HONEST_NULL`: `H1`, `H2`, `H3`, `H5`; `1 INVALID`: `H4`).
- **Independent Post-Run Audit (`CAVITY_REVIEW_POST.md`):** **`PASS WITH CAVEATS`** (`0 P0 · 0 P1 · Non-blocking reporting corrections preserved verbatim below`).
- **Determinism & Replay:** Forward locked run (`-B`, `5095.2s`) and full reverse-order replay (`-B -O --verify --reverse`, `4881.8s`, D3 -> D2 -> D1 secondaries -> D1 fixed + switching) passed **byte-for-byte** (`7/7` `receipts.sha256` verified).

### 1. Custody Chain, Commits & Formal Proof Receipts

| Artifact / Stage | Commit / SHA-256 | Notes |
|---|---|---|
| Commit 1 (Preregistration) | `3d663303ae704688fb9f9379a5fa7116be3bf1d8` | `CAVITY_PROTOCOL.md` + `cavity_inputs.sha256` |
| Commit 2 (R2-approved lock) | `6e7cbbb23749187997395d36c44b301900ca5a5f` | Completed D1 + D2; halted at D3 rank `234 < 256` (`cavity01_aborted_d3_rank234/`) |
| Commit 2b (Surgical rank fix) | `a27229c9a84f9866ca267e67aff23ab040bbdb4e` | `+32/-7` lines (`cavity_transfer.py`, `cavity_summary.py`, `cavity_view.py`, `test_cavity.py`); protocol/inputs/Lean/cohorts/physics/runner byte-identical |
| `pre_run_bundle_sha256` (Commit 2b) | `a041f6dc3ebfd050c62a342d877a1ea55d2c5343c1d33d15cf748692d3f17e98` | `10` study files, `31` dependency files, `138` unique inputs |
| `pre_run_bundle_sha256` (Aborted C2) | `665fe173387acf8ff8e83ba4c14bccef34b4653f1575e0946cf13e30836741d5` | D1 fixed, D1 secondaries, D2 byte-identical after bundle-ID substitution |
| `CAVITY_PROTOCOL.md` | `66a5a4cde3b1d7f648a792a78f0c879cb54bbe537b4007e8c265cf67c4b4cdea` | Byte-identical across Commits 1, 2, 2b |
| `cavity_inputs.sha256` | `cbafd8129fe98c120dea972c52f6acb5611d36632ee1b7c5572deba8cfcaf8dc` | `25/25` direct inputs verified |
| `lean/DrivenPauliLattice.lean` | `d5a24c6ae626fd05df1a4861dff9f554367d3cbc48ca312b6433af6a889bee86` | `9/9` theorems, `0 sorry`, `[propext, Classical.choice, Quot.sound]` only |
| Exclusion universe (`3,751` keys) | `4aa90bec3d61a7e732e58c100c7aa9870f7f44b300bb4fba04fab04a7325d238` | `19/19` cohort seals verified; `0` prohibited crossings |
| `summary.json` (`197,627` bytes) | `fe1da7849ea9c8a622425363a91b5e86531f16ead82ea110f29cdbd9e359e4b3` | Independently reconstructed byte-for-byte |
| `comparison.html` (`28,433` bytes) | `bb834391c03243125ea80f86ee0e9b0c5b7f1892ca0704d475c59dc110d71cc3` | Independently reconstructed byte-for-byte |
| `receipts.sha256` | `8afc9ccea7aa58a30bb809db715757f8c12eb10102421643373b86b45bf9dd58` | `7/7` confirmatory files verified |

### 2. Preregistered Confirmatory Gates (Holm-5, $\alpha = 0.05$)

| Gate | Domain & Primary Endpoint | Raw Sig | Positive | Worst / Blocking Comparator | $\Delta_{\min}$ | Gate $p_{\mathrm{raw}}$ | Holm-5 $p$ | Verdict |
|---|---|---:|---:|---|---:|---:|---:|---|
| **H1** | `D1` dual `dg` + `mp` (`110 -> 224`, equal-comp MAE) | `9/14` | `10` | `mp:kridge_loocv` | `-2.1297 °C` | `0.99998` | `1.00000` | **`HONEST_NULL`** |
| **H2** | `D1` switching `dg <-> mp` (integrated equal-comp MAE) | `5/8` | `5` | `dg_to_mp:switch_gamma_only` | `-1.4734 °C` | `0.99972` | `1.00000` | **`HONEST_NULL`** |
| **H3** | `D2` solid/liquid (`91 -> 197`, equal-comp Brier) | `2/7` | `7` | `kta_static` | `+0.0003` | `0.46331` | `1.00000` | **`HONEST_NULL`** |
| **H4** | `D3` static Pauli `256`-D (`499 -> 536`, mol Top-10) | `2/6` | `4` (+1 tie, 1 inv)* | `sparse_live_2d` (rank `234 < 256`) | `None` | `1.00000` | `1.00000` | **`INVALID`** |
| **H5** | `D3` driven Qwen `256`-D (`499 -> 536`, mol Top-10) | `4/8` | `8` | `cav_shadow` | `+0.1866 pp` | `0.49911` | `1.00000` | **`HONEST_NULL`** |

*\*Note on H4 positive count:* `summary.json` records `n_positive = 5` because the exact molecule-weighted tie between `pauli_e7c_frozen` (`41/536`) and `static_kridge_full_g1` (`41/536`) accumulated a floating-point residual of `+1.6653e-16` in `cavity_summary.py:399`. Scientifically, H4 has `4` strict improvements, `1` exact tie, and `1` invalid comparison.

### 3. Living-Lattice Channel Reorganization & Trajectory Certification

All `119/120` individually recorded trajectories (every primary, switching, reversibility, and CV5 arm) and all `480` sham trajectories (`30` aggregates) passed exact step-doubling refinement (`dx_inf <= 1e-4`, `dE <= 1e-7`) and budget conservation (`<= 4.44e-15`). The single uncertified trajectory across the entire archive was the secondary `cav_shadow` fold 0 on D1 `direct_reserved` (`dx_inf = 2.0858e-6`, `dE = 6.8989e-6 > 1e-7`, `min_amp = 5.8516e-6`), whose predictions and pooled contrast were properly recorded as unavailable (`INVALID`).

| Primary Trajectory | Certified | Capital $E_0 \to E_{\mathrm{end}}$ | Terminal $\lambda$ | Top 3 Discovered Channels ($p_{\mathrm{comp}}$) | Refine `dx_inf` / `dE` |
|---|---|---:|---:|---|---:|
| `D1 dg` (Hydration) | `True` | `-0.1714 -> -0.0915` | `0.0055` | `Elec_TPSA 27.4%`, `HBond 24.9%`, `MACCS 23.3%` | `1.76e-6` / `1.36e-8` |
| `D1 mp` (Melting Pt) | `True` | `-0.1699 -> -0.1257` | `0.0641` | `FCFP4 24.6%`, `MACCS 14.7%`, `Elec_TPSA 14.4%` | `2.19e-6` / `1.41e-8` |
| `D1 dg -> mp` | `True` | `-0.1379 -> -0.1227` | `0.0394` | `MACCS 28.3%`, `Elec_TPSA 25.7%`, `FCFP4 21.2%` | `1.70e-6` / `6.35e-9` |
| `D1 mp -> dg` | `True` | `-0.1189 -> -0.0900` | `0.0062` | `Elec_TPSA 35.3%`, `MACCS 25.2%`, `HBond 17.1%` | `2.82e-6` / `1.54e-8` |
| `D2 state` (Solid/Liq) | `True` | `-0.2536 -> -0.2233` | `0.1909` | `Topo_Flex 25.4%`, `LogP_Fsp3 19.3%`, `Elec_TPSA 18.2%` | `2.51e-6` / `8.82e-9` |
| `D2 Qwen` (32-D lang) | `True` | `-0.4764 -> -0.4726` | `1.9096` | `Topo_Flex 21.0%`, `LogP_Fsp3 14.0%`, `ECFP2 12.5%` | `1.49e-6` / `2.79e-9` |
| `D2 ZeroNN` (32-D lang) | `True` | `-0.4369 -> -0.4337` | `1.1170` | `Topo_Flex 22.8%`, `LogP_Fsp3 18.6%`, `FCFP4 12.1%` | `1.34e-6` / `1.68e-9` |
| `D3 Qwen` (256-D lang) | `True` | `-0.4764 -> -0.4709` | `1.9243` | `FCFP4 25.2%`, `ECFP6 17.1%`, `ECFP4 14.4%` | `1.41e-6` / `5.75e-9` |
| `D3 ZeroNN` (256-D lang) | `True` | `-0.4566 -> -0.4511` | `1.1764` | `FCFP4 26.2%`, `ECFP6 16.7%`, `ECFP4 15.9%` | `1.41e-6` / `4.15e-9` |

- `D1 dg` vs `D1 mp` composition distance: `L1 = 0.9078`, `cos = 0.7081`, `x_linf = 3.4546`.
- `D3 Qwen` vs `D3 ZeroNN` composition distance: `L1 = 0.0973`.

### 4. Domain D1 — Dual Physical Environments (`dg`, `mp`) & Switching (`110 -> 224`, `137` Test Components)

#### D1 Fixed Split (`H1`: `9/14` raw sig, `HONEST_NULL`)
- **`D1 dg` (kcal/mol, lower better):** `cav_live` achieved **`1.7870`** comp-MAE (`1.8635` mol-MAE, `r = 0.8047`, `rho = 0.8229`), beating all `7/7` required comparators at $p_{\mathrm{raw}} \le 0.00608$:
  - vs `kta_static` (`1.8698`): $\Delta = +0.0827$, 95% CI `[+0.0212, +0.1460]`, $p = 0.00608$
  - vs `kridge_loocv` (`1.8848`): $\Delta = +0.0978$, 95% CI `[+0.0231, +0.1715]`, $p = 0.00573$
  - vs `cav_gamma_only` (`1.8888`): $\Delta = +0.1018$, 95% CI `[+0.0250, +0.1759]`, $p = 0.00456$
  - vs `cav_gamma_matched` (`1.8888`): $\Delta = +0.1018$, 95% CI `[+0.0257, +0.1766]`, $p = 0.00458$
  - vs `frozen_unif` (`2.2082`): $\Delta = +0.4211$, 95% CI `[+0.2829, +0.5551]`, $p = 0.00001$
  - vs `cav_sham` (`2.5801`): $\Delta = +0.7931$, 95% CI `[+0.5902, +0.9940]`, $p = 0.00001$
  - vs `cav_shadow` (`3.9617`): $\Delta = +2.1746$, 95% CI `[+1.1016, +3.5629]`, $p = 0.00001$
  - Auxiliary `cav_mix_only`: `2.0787`. Provenance breakdown on `dg` (`direct` $n=50$ / `reserved` $n=31$ / `direct+reserved` $n=81$ / `indirect` $n=143$): `cav_live` = `1.7858 / 1.2228 / 1.5764 / 1.8862` vs `kridge_loocv` `1.8399 / 1.4777 / 1.7061 / 1.9643`.
- **`D1 mp` (°C, lower better):** `cav_live` achieved **`46.8951`** comp-MAE (`51.7345` mol-MAE, `r = 0.7826`, `rho = 0.8350`), beating `frozen_unif` (`51.9495`, $\Delta = +5.0544$, $p = 0.00001$) and `cav_sham` (`65.2468`, $\Delta = +18.3517$, $p = 0.00001$), edging `cav_shadow` (`47.2109`, $\Delta = +0.3158$, $p = 0.30509$), **and losing to**:
  - `kridge_loocv` (`44.7654`, $\Delta = -2.1297$, 95% CI `[-3.0181, -1.2310]`, $p = 0.99998$)
  - `cav_gamma_matched` (`45.2735`, $\Delta = -1.6215$, $p = 0.99980$)
  - `cav_gamma_only` (`45.3221`, $\Delta = -1.5729$, $p = 0.99966$)
  - `kta_static` (`46.2677`, $\Delta = -0.6274$, $p = 0.89399$)
  - Auxiliary `cav_mix_only`: `53.0165`.

#### D1 Environment Switching & Reversibility (`H2`: `5/8` raw sig, `HONEST_NULL`)
- **`dg -> mp` (checkpoints $t \in \{0, 64, 128, 192, 256\}$, integrated comp-MAE °C):**
  - `switch_gamma_only`: `[42.793, 42.562, 42.612, 42.633, 42.640]` -> integrated **`42.631`**
  - `wrong_env_frozen` (`dg`-adapted composition frozen): `[42.793, 42.793, 42.793, 42.793, 42.793]` -> integrated **`42.793`**
  - `switch_live`: `[42.793, 43.684, 44.280, 44.621, 44.871]` -> integrated **`44.104`** (beat `switch_shadow` `60.896`, $p = 0.00001$; beat `switch_sham` `51.111`, $p = 0.00001$; beat `cold_B` `48.010` by `+3.906 °C`, $p = 0.00411$; **lost** to `switch_gamma_only` by `-1.4734 °C`, $p = 0.99972$, and `wrong_env_frozen` by `-1.3110 °C`, $p = 0.98641$).
- **`mp -> dg` (checkpoints $t \in \{0, 64, 128, 192, 256\}$, integrated comp-MAE kcal/mol):**
  - `switch_shadow`: `[1.996, 1.879, 1.823, 1.782, 1.773]` -> integrated **`1.8419`**
  - `switch_live`: `[1.996, 1.895, 1.855, 1.828, 1.809]` -> integrated **`1.8699`** (beat `wrong_env_frozen` `1.9957`, $\Delta = +0.1259$, $p = 0.00001$; beat `switch_gamma_only` `1.9546`, $\Delta = +0.0848$, $p = 0.00007$; beat `switch_sham` `2.2910`, $\Delta = +0.4211$, $p = 0.00001$; **lost** to `switch_shadow` by `-0.0280`, $p = 0.98837$; vs `cold_B` `1.9035`, $\Delta = +0.0336$, $p = 0.05598$).
- **Reversibility:** `dg -> mp -> dg`: `p_cos = 0.9715`, `p_l1 = 0.3276`, `rev_comp_mae = 1.8166` (vs original `1.7870`). `mp -> dg -> mp`: `p_cos = 0.8280`, `p_l1 = 0.7286`, `rev_comp_mae = 44.4044 °C` (vs original `46.8951 °C`).

#### D1 Secondary Sensitivities (Exploratory)
- **5-fold CV (`334` molecules, `139` components):**
  - `dg` comp-MAE: `kta_static` `1.2355`, `kridge_loocv` `1.2532`, `cav_live` `1.2548`, `cav_gamma_only` `1.2551`, `cav_gamma_matched` `1.2580`, `cav_shadow` `1.3127`, `cav_mix_only` `1.3271`, `frozen_unif` `1.4168`, `cav_sham` `2.2086`.
  - `mp` comp-MAE: `kta_static` `33.9713`, `cav_live` `34.0022` (numerically ahead of `kridge_loocv` `34.3468`, $p = 0.31199$, and `cav_gamma_only` `34.4867`, $p = 0.25320$), `cav_gamma_matched` `34.5264`, `cav_mix_only` `36.3428`, `cav_shadow` `36.6063`, `frozen_unif` `38.0489`, `cav_sham` `53.2752`.
- **`direct+reserved` 5-fold CV (`116` molecules, `72` components, `dg`):** `kridge_loocv` `1.0355`, `kta_static` `1.0392`, `cav_gamma_only` `1.0403`, `cav_gamma_matched` `1.0437`, `cav_live` `1.0707` (trailing regularization controls), `cav_mix_only` `1.2636`, `frozen_unif` `1.2935`, `cav_sham` `1.8073`, `cav_shadow` `UNAVAILABLE` (fold 0 energy-refinement failure).

### 5. Domain D2 — Physical State (`91 -> 197`, `164` Test Components) & Separate Appearance Language

- **Fixed split (`H3`: `2/7` raw sig, `HONEST_NULL`):** `cav_live` ranked #1 numerically on both primary equal-component Brier (`0.14296`) and secondary Balanced Accuracy (`82.48%`, solid recall `79.12%`, liquid recall `85.85%`), beating `cav_sham` (`0.18933`, $p = 0.00001$) and `cav_shadow` (`0.15879`, $p = 0.02515$), but was indistinguishable from `kta_static` (`0.14329`, $\Delta = +0.00033$, $p = 0.46331$), `cav_gamma_matched` (`0.14442`, $p = 0.36629$), `kridge_loocv` (`0.14444`, $p = 0.36685$), `cav_gamma_only` (`0.14448`, $p = 0.36561$), and `frozen_unif` (`0.15047`, $p = 0.12629$).
- **Secondary physical splits (comp-Brier / Balanced Acc):**
  - `organic272`: `kridge_loocv` `0.13000` / `85.18%`, `cav_gamma_only` `0.13007` / `85.18%`, `cav_gamma_matched` `0.13059` / `85.80%`, `kta_static` `0.13164` / `83.46%`, `cav_live` `0.13195` / `82.09%`, `frozen_unif` `0.13979` / `83.46%`.
  - `5-fold CV`: `cav_gamma_only` `0.13301` / `83.68%`, `kridge_loocv` `0.13323` / `82.64%`, `kta_static` `0.13350` / `82.64%`, `cav_gamma_matched` `0.13351` / `83.33%`, `frozen_unif` `0.13481` / `83.33%`, `cav_live` `0.13831` / `81.94%`.
- **Separate D2 Appearance Language (`32`-D, mol Top-10):**
  - Qwen: `cav_gamma_only` / `cav_gamma_matched` / `kridge_loocv_charge` `13.20%`, `kta_static` `12.69%`, `frozen_unif` `12.18%`, `cav_shadow` `11.17%`, `cav_live` `10.66%`, `cav_sham` `10.60%`, `cav_live_direct` `9.64%`.
  - ZeroNN: `cav_live_direct` `14.72%`, `kridge_loocv_direct` `14.21%`, `kta_static_direct` `12.69%`, `cav_gamma_only` / `cav_gamma_matched` / `kridge_loocv_charge` `12.18%`, `cav_live` / `frozen_unif` / `kta_static` `11.68%`, `cav_shadow` `10.66%`, `cav_sham` `10.09%`.

### 6. Domain D3 — Stem- & Structure-Disjoint Drug Language Transfer (`499 -> 536`, `91` Test Components, $n_{\mathrm{eff}} = 29.63$)

- **Complete `256`-D Qwen Scoreboard (`24` JSON rows total: `2` sparse rows unavailable at numerical rank `234 < 256`, `1` privileged spelling ceiling `88.62%`, `21` scorable chemistry-based rows including `cav_sham` aggregate):**
  - **3-way tie #1 among scorable chemistry rows (`43/536 = 8.02%` mol Top-10):** `cav_live` (`comp 6.46%`), `cav_mix_only` (`comp 5.90%`), `e7c_kridge_loocv_charge` (`comp 6.86%`).
  - Next tier: `cav_shadow` `7.84%` (`comp 6.02%`); `pauli_e7c_frozen` `7.65%` (`comp 6.71%`); `static_kridge_full_g1` `7.65%` (`comp 7.21%`); `kta_static` `7.65%` (`comp 5.82%`); `static_kridge_full_g01` `7.09%`; `e7c_kridge_loocv_direct` `6.90%`; `frozen_unif` `6.72%` (`comp 4.36%`); `kta_static_direct` / `static_kridge_full_g10` `6.53%`; `static_kridge_full_g001` `6.16%`; `cav_gamma_only` / `cav_gamma_matched` / `kridge_loocv_charge` / `kridge_loocv_direct` / `cav_live_direct` `5.97%`; `unscreened_profile` `4.85%`; `cav_sham` `4.79%`; `static_nw_full` `2.43%`.
- **`H4` (`256`-D Static Pauli Replication — `INVALID`):** `sparse_live_2d` unavailable (`rank 234 < 256`). Across the `5` estimable comparators, `pauli_e7c_frozen` (`41/536 = 7.65%`) beat `unscreened_profile` (`4.85%`, `+2.80 pp`, $p = 0.00982$) and `static_kridge_full_g001` (`6.16%`, `+1.49 pp`, $p = 0.04852$), tied `static_kridge_full_g1` (`41/536 = 7.65%`, `0.00 pp`, $p = 0.56970$), and numerically edged `static_kridge_full_g01` (`+0.56 pp`, $p = 0.32668$) and `static_kridge_full_g10` (`+1.12 pp`, $p = 0.24901$). On `128`-D sensitivity (where `sparse_live_2d` is valid at `3.73%`), `pauli_e7c_frozen` scored `5.97%`, trailing `static_kridge_full_g01` (`6.72%`) and `static_kridge_full_g001` (`6.53%`).
- **`H5` (`256`-D Driven Qwen Adaptation — `4/8` raw sig, `HONEST_NULL`):** `cav_live` (`8.02%`) beat `cav_sham` (`+3.23 pp`, $p = 0.00872$), `cav_gamma_only` (`+2.05 pp`, $p = 0.02403$), `kridge_loocv_charge` (`+2.05 pp`, $p = 0.02455$), and `cav_gamma_matched` (`+2.05 pp`, $p = 0.02462$); marginally edged `frozen_unif` (`+1.31 pp`, $p = 0.06034$) and `kridge_loocv_direct` (`+2.05 pp`, $p = 0.06066$); and did not separate from `pauli_e7c_frozen` (`+0.37 pp`, $p = 0.42634$) or `cav_shadow` (`+0.19 pp`, $p = 0.49911$).
- **D3 Sensitivities (Exploratory):**
  - Equal-component Qwen `256`-D: `cav_live` (`6.46%`) beat `cav_gamma_matched` (`+2.24 pp`, $p = 0.01171$), `cav_gamma_only` (`+2.17 pp`, $p = 0.01332$), `kridge_loocv_charge` (`+2.17 pp`, $p = 0.01342$), `frozen_unif` (`+2.10 pp`, $p = 0.01600$), and `cav_sham` (`+2.59 pp`, $p = 0.03159$), while trailing `pauli_e7c_frozen` (`-0.25 pp`, $p = 0.58451$).
  - Generic-name-disjoint `465` drugs (`256`-D Qwen): `cav_live` beat `cav_gamma_only`/`cav_gamma_matched`/`kridge_loocv_charge` (`+1.94 pp`, $p = 0.045–0.047$) and `cav_sham` (`+3.21 pp`, $p = 0.00685$), tied `cav_shadow` (`0.00 pp`).
  - ZeroNN `256`-D: `pauli_e7c_frozen` and `cav_shadow` led at `7.09%`, ahead of `e7c_kridge_loocv_charge` (`6.90%`), `cav_mix_only` (`6.72%`), `cav_live` (`6.53%`), `cav_gamma_only` / `kridge_loocv_charge` (`5.78%`), `frozen_unif` (`5.60%`), `unscreened_profile` (`4.66%`), `cav_sham` (`4.00%`).
  - Spelling-adjusted Qwen `256`-D: `cav_live` dropped to `2.43%` (vs `cav_shadow` `2.80%`, `cav_sham` `2.69%`, `pauli_e7c_frozen` `1.68%`), confirming no hidden spelling-shortcut advantage.
  - `128`-D Qwen: `cav_live` tied `cav_gamma_only`, `cav_gamma_matched`, and `kridge_loocv_charge` at `6.34%`.

### 7. Required Verbatim Audit Caveats (From `CAVITY_REVIEW_POST.md`)

1. **Confirmatory status.** "M3D-21 passed 0/5 preregistered Holm-5 gates. H1, H2, H3 and H5 are honest nulls. H4 is invalid. Every adjusted gate p-value is 1.0. Individual raw contrasts and secondary analyses remain exploratory."
2. **Post-abort amendment.** "Commit 2b followed an aborted Commit 2 execution that had already completed D1 and D2. The amendment enabled graceful propagation of insufficient chart rank. All completed earlier receipts reproduce byte-for-byte after substitution of the bundle digest. No outcome, threshold, comparator or physical law was changed."
3. **Numerical rank.** "The shared sparse reference chart has numerical rank 234 under the locked Gram-eigenvalue tolerance. Both sparse arms are unavailable at 256 dimensions and evaluable at 128. H4 cannot receive confirmatory replication credit."
4. **Floating-point tie.** "The archived H4 positive-count field reports five positives because an exactly tied molecule-weighted comparison accumulated a floating-point residual of 1.6653345369377348e-16. E7c and static ridge g1 each retrieve 41/536. The scientifically correct count is four strict improvements, one tie and one invalid comparison. The verdict is unaffected."
5. **Ranking denominator.** "At 256 dimensions, the complete scoreboard contains 24 rows including the sham aggregate and privileged spelling control. Two sparse rows are unavailable. Among 21 scorable chemistry-based rows including the sham aggregate, live, mix-only and E7c LOO-CV charge tie at 43/536. Privileged spelling achieves 88.6194%."
6. **Report coverage.** "The HTML scoreboard omits the available live-direct and KTA-direct rows. The complete JSON scoreboard is authoritative for method counts and rankings."
7. **Reference diversity.** "D1 uses two connected structural components comprising 88 and 22 molecules. These contain nine distinct nonempty Murcko scaffolds and sixteen scaffold-empty molecules. Describing the reference set as exactly two scaffolds is inaccurate."
8. **Hydration provenance.** "The 218 indirect hydration records may share physical dependencies with melting through vapor pressure and solubility. The direct-plus-reserved sensitivity does not reproduce the fixed-split advantage over regularization controls. Its fold-zero shadow trajectory failed energy refinement and the pooled shadow comparison is unavailable."
9. **Switching attribution.** "Hydration-adapted frozen composition outperformed fresh melting adaptation numerically. Inherited gamma-only also outperformed full switching on the registered integrated melting endpoint. Reverse switching lost to shadow. The return trajectories did not exactly recover their original allocations. Seamless or reversible beneficial adaptation is unconfirmed."
10. **Reference-size explanation.** "The melting CV improvement relative to ridge is numerical and nonsignificant. CV changes reference size, composition and evaluation design together. Reference diversity and regularization dominance remain explanatory hypotheses."
11. **State-label scope.** "D2 labels are text-derived PubChem annotations rather than controlled-temperature phase measurements. Brier uses clipped predictions and equal-component weighting. Balanced accuracy is a separate secondary measure. Appearance-language targets were analyzed separately."
12. **Language robustness.** "The live advantage over frozen E7c reverses under equal-component weighting and ZeroNN. At 128 dimensions live ties gamma-only and ridge charge. Generic-scaffold sensitivity ties shadow. Spelling-adjusted Qwen falls to 2.4254%, below shadow at 2.7985%. The results do not establish language-independent chemical superiority."
13. **Inference limitations.** "Sign-flip inference assumes conditional component sign symmetry. The registered p-values use deterministic Monte Carlo sampling with a plus-one correction. D3 shares a 536-candidate gallery and has size-weighted effective component count 29.63036. The 465-query sensitivity retains that gallery. Five-fold sensitivities have overlapping reference sets and approximate inference."
14. **Mechanistic boundary.** "The cavity objective is exactly negative half normalized conditional leave-one-out multi-kernel ridge error with reference feature scales held fixed. Its ascent is non-concave and guarantees neither global optimality nor improved held-out retrieval. Observed channel movement establishes adaptive reorganization without establishing an independent benefit from full feedback."
15. **Numerical diagnostics.** "The archive contains 119 certified individually recorded trajectories, one invalid secondary shadow, and 480 certified shams represented through 30 aggregate records. Sham-level Euler and budget extrema are not independently recoverable from these aggregates. Shadow Euler diagnostics cover the initial and terminal gradient evaluations. The minimum-potential-step diagnostic is initialized at zero and therefore cannot report a strictly positive minimum."
16. **Evidence boundary.** "The cohorts are untouched relative to the specified M3D exclusion universe and reuse previously archived M2D panels and language representations. The formal results establish mathematical identities and conditional continuous-time properties. Empirical transfer and numerical implementation remain separate evidence claims."
