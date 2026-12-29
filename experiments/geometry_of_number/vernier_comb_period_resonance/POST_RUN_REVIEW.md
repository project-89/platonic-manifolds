# Post-Run Independent Audit Record — Experiment `R-J12` (`vernier_comb_period_resonance`)

- **Audit Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`P0: 0 · P1: 0 · P2: 0`)
- **Independent Auditor:** Cold-start `antigravity / gemini-4-carbon` (`thought_level: "high"`, strictly read-only) — [R-J12 Post-Run Independent Audit (Carbon High)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A202a6be9-3d5a-4d23-8bb3-02e33349aa98%3Adelegate-task%3Arj12-postrun-audit-carbon)
- **Evidence Tiers Verified:** **`PROVEN (Lean 4)`** (`12` kernel-checked declarations in [`../vernier_comb_period_resonance_proof/VernierCombPeriodResonance.lean`](../vernier_comb_period_resonance_proof/VernierCombPeriodResonance.lean)) + **`MEASURED (Audited)`** (`4/4` gates, `45/45` checks, `16/16` Holm–Bonferroni sign tests across `68` sealed confirmatory worlds)

---

## 1. Custody, Replay & Clean-Room Verification Matrix

| Audit Dimension | Expected / Locked Target | Observed Independent Result | Status |
|---|---|---|---|
| **Git `PIN` (`ARCHIVE^`)** | `b077a79572b7dd5d3f780f5a550888690e371097` | Exact match (`git_clean_at_run: true`, `git_head_at_run == PIN`) | **PASS** |
| **Git `ARCHIVE`** | `702d3b01eca989e40f98636b4cd0330163b3099f` | Exact match (`ARCHIVE^ == PIN`, strictly 5 added files under `results/.../vernier_comb_period_resonance/`) | **PASS** |
| **Bundle SHA-256 (`12/12` files)** | `5276b4fea2821d819d13b133dd9aacdfd128663a9a0cb3e27c6fcbd540ec79ef` | Exact match across `run.py --print-bundle-sha`, `REVIEW.md`, and `verdict.json` | **PASS** |
| **Archive SHA-256 Sidecar** | `shasum -a 256 -c receipts.sha256` (`4/4 OK`) | `verdict.json`, `gate1_audit.json`, `per_world.json`, `raw_arrays.npz` (`4/4 OK`) | **PASS** |
| **Bit-Exact Replay (`-B` & `-B -O`)** | `4/4` archive artifacts match SHA-256 | Verified under **both** `python3 -B -O` (`32.4s`) and `python3 -B` (`37.0s`) | **PASS** |
| **Lean 4 Kernel Check (`-B` & `-B -O`)** | `12` decls, `0 sorry`, standard axioms on `Foundation 1917d802...` | `VERIFIED 12 declarations, 0 sorry, standard axioms only.`, byte-identical to `receipt.json` | **PASS** |
| **Confirmatory Seed Disjointness** | `68` unique seeds (`4+24+24+16`) `>= 1900000` | `[1900000..1900316]`, `0` duplicates, strictly disjoint from all `DEV` seeds (`< 1900000`) | **PASS** |
| **Clean-Room Recomputation** | All `45/45` checks & `16/16` Holm tests without importing `score.py` | `45/45` booleans & `16/16` `p_holm` + all summary scalars match (`0.000e+00` diff) | **PASS** |
| **`raw_arrays.npz` & Hygiene** | Finite arrays consistent with `per_world.json`, `0` path leaks | `112/112` arrays finite (`0` NaN/Inf, all `>= 0`), `0` local-path leaks | **PASS** |

### Verified Artifact Digests (`results/geometry_of_number/vernier_comb_period_resonance/receipts.sha256`)
- `aed51549e02b2093d371b1adebd98b8c52cc50294fc43e4e93375bba9a295c06` — `verdict.json`
- `1a24686068d5432d96e4c689b5680304a392db3d83761aa0372dde7b74c96e70` — `gate1_audit.json`
- `0f227f978d068806fb09ea2c19489db7baf6b489563b665ec5677a5bcbf68453` — `per_world.json`
- `e329b01c731b3b8100db6b595fe8edf5d887fd51561b4d65b3d769ee90cd3551` — `raw_arrays.npz`

---

## 2. Single-Loss Forensic Note — Gate 2 `vs_simple_leaky_comb` (`23W / 1L`, Seed `1900108`)

Across all `24` sealed Gate-2 worlds, both `living_vernier_airy_clr` and `simple_leaky_comb` achieved `exact = 1.0`, `jammed_detect = 1.0`, and `glitch_auroc = 1.0`, so per-world composite differences equal `0.30 * (bond_purity_living - bond_purity_leaky)`. On `23/24` worlds, `4`–`8` of the `15` corrupted 5-of-7 CRT subsets reconstructed in-horizon aliases (`< 1,000,000`) with Airy score `~5/7 = 0.714 < 4/r_cons = 0.80`; `living_clr` starved them toward zero (`cons_purity = 0.95–0.99`, `bond_ratio = 21×–26×`), whereas `simple_leaky` kept every in-horizon corrupted bond alive (`cons_purity = 0.47–0.64`, `bond_ratio ≈ 1.20×`).

On the single exception (`seed = 1900108`, `n_true = 945,847`, `jammed_comb = 5` [`m = 29`]), modular arithmetic near the top of `[100000, 999999]` placed `14/15` corrupted 5-of-7 subsets above `MILLION_HORIZON = 1,000,000`, so the shared horizon domain gate zeroed them for both arms, leaving only `1/15` in-horizon corrupted subset. With `simple_leaky`'s linear `min(|z_hat|, 1)` tooth damping slightly raising its single-comb `tooth_purity`, `simple_leaky` edged `composite_score` by `+0.012178` (`0.974403` vs `0.962225`), even though `living_clr` still suppressed the lone surviving corrupted consensus bond by **`26.31×`** compared to `simple_leaky`'s **`1.20×`**.

---

## 3. Mandatory Epistemic Guardrails (Preserved Across All Summaries)

1. **Classical Wave & Frequency-Comb Physics Only:** All theoretical and empirical results concern classical coupled-oscillator wave resonance, multi-comb Vernier heterodyne strobing of coherent periodic signals, and multi-rhythm spectroscopy — zero claims toward quantum period-finding, cryptographic applications, or circumventing classical information-theoretic limits.
2. **Transparent `living` vs. `simple_leaky` Point-Estimate Parity (`1.000`):** Both `living` and `simple_leaky` reach `1.000` (`24/24`) exact million-scale recovery in Gate 2 and `fundamental_f1 = 1.000` in Gate 3A (while `frozen_k` collapses to `exact = 0.000` in Gate 2 and `F1 = 0.607` in Gate 3A under coherent decoy bursts). The statistically decisive wins over `simple_leaky` (`23/24` in Gate 2, `24/24` in Gate 3A, $p_{\mathrm{Holm}} \le 1.49 \times 10^{-6}$) come from **critical `4/r` bond starvation** (`overtone_extinction_purity = 0.9949` vs `0.8416`, `bond_purity = 0.8493` vs `0.7522`, and `23.21×` vs `~1.20×` consensus suppression), not raw argmax point accuracy alone.
3. **Common-Mode Specificity of Active Jitter Expansion (`κ = 4.0×`):** Closed-loop blind pilot timing compensation rescues super-horizon tones (`16/16` exact) *only* when the sub-horizon pilot channel shares common-mode master-clock jitter with the signal strobes; under uncorrelated white timing jitter of identical marginal variance, the identical blind controller honestly extinguishes (`0/16` exact, `k_win_mean = 0.00745`).
4. **Rayleigh Time-Bandwidth Fidelity:** Hierarchical coarse-to-fine comb zoom compresses oscillator count (`64` vs `~480`) strictly inside the super-Rayleigh duration regime (`T_long = 160.0 = 2.4 / Δf`, `16/16` resolved) and honestly blurs (`0/16` resolved) below the Rayleigh duration threshold (`T_short = 9.5 < 1 / (6 Δf)`).
5. **Bounded-Horizon Premise & Synthetic Simulation Scope:** Byzantine 5-of-7 CRT fault tolerance relies on the pre-declared bounded window $0 \le N^* < 10^6 < 1{,}062{,}347$, and all `68` confirmatory worlds are deterministic synthetic wave simulations awaiting physical optical/acoustic or real-world sensor bench tests.
