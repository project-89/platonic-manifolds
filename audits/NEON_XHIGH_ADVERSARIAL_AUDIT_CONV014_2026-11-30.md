---
# PROJECT 89 DOCUMENT METADATA
doc_id: neon-xhigh-adversarial-audit-conv014-001
version: 1.0.0
last_updated: 2026-11-30
status: active
author: Antigravity (Neon Xhigh Independent Referee) + Claude Opus 5.5 Cross-Audit
contributors: [Michael Sharpe]

# DOCUMENT RELATIONSHIPS
parent_docs:
  - doc_id: coherence-lattice-convergence-ledger-001
    relationship: audits
related_docs:
  - doc_id: findings-fiber-bundle-50k-lm-001
    relationship: audits
  - doc_id: findings-track-b-compositional-001
    relationship: audits
  - doc_id: paper-coherence-capital-gauge-atlas-001
    relationship: audits

# CONTENT CLASSIFICATION
domain: intelligence
sub_domain: coherence-lattice
keywords: adversarial-audit, dual-model, neon-xhigh, opus-5-5, conv-014, zero-nn, track-a, track-b, paper-4

# SYNCHRONIZATION
last_sync: 2026-11-30
sync_notes: Independent zero-trust dual-model (Neon Xhigh + headless Claude Opus 5.5) post-commit adversarial audit of CONV-014 (zero_nn v0.5.0) across platonic-manifolds@745987b, coherence-lattice@847880c, and wayfaring@0ebd8d19e.
---

# Dual-Model Post-Commit Adversarial Audit — `CONV-014` (`zero_nn v0.5.0`)

**Referees:** Neon Xhigh (independent lead referee + adjudicator) & Claude Opus 5.5 (`claude -p --model opus --effort high --permission-mode plan`, raw report archived verbatim at [OPUS_CROSS_AUDIT_CONV014_TRACKB_SYNTHESIS_2026-11-30.md](OPUS_CROSS_AUDIT_CONV014_TRACKB_SYNTHESIS_2026-11-30.md))  
**Date:** 2026-11-30  
**Target Commits Audited:**
- `platonic-manifolds` (`HEAD = 745987b2cda539183539138c0ef6d1818d08432f`)
- `coherence-lattice` (`847880c`, immediately beneath `ec6ed9a` Foundation pin)
- `wayfaring` (`0ebd8d19e`, immediately beneath `3a9c8f4` compression commit)  
**Hygiene Mode:** Strictly read-only on all tracked repository files (`PYTHONDONTWRITEBYTECODE=1`, `pytest -p no:cacheprovider`, zero edits/commits/pushes, zero files written outside the two designated audit markdowns).

---

## 1. Executive Dual-Model Verdict: **`CONDITIONAL PASS`**

| Auditor / Consensus | Verdict | P0 (Blockers) | P1 (Significant) | P2 (Minor / Polish) |
|---|---|---:|---:|---:|
| **Neon Xhigh (Independent Pass)** | `CONDITIONAL PASS` | **0** | **1** | **11** |
| **Claude Opus 5.5 (Fresh Headless Pass)** | `CONDITIONAL PASS` | **0** | **2** | **12** |
| **Adjudicated Dual-Model Consensus** | **`CONDITIONAL PASS`** | **0** | **2** | **15** |

### Core Referee Summary
- **Zero P0 Blockers:** Both models independently found **zero data leakage, zero causality violations, zero normalization errors, zero statistical calculation bugs, zero SHA-256 hash mismatches, zero numerical table discrepancies, zero `<local-home>/` or username leaks in `platonic-manifolds`, zero `cache/*.npz` files committed, and zero unintended mutations to `zero_nn/{coherence_capital,sparse_coherence_capital,procrustes_gauge}.py`**. All `43/43` unit tests, all `6/6` Paper 4 live invariants + `7/7` frozen JSON receipts, and `4/4` byte-identical `Agg` PNG figure regenerations passed.
- **Two Consensus P1s (Both Framing / Cross-Repo Provenance — Zero Re-Run Required to Fix Prose):**
  1. **`P1-1` (Track B Part B2-(ii) Tier 2 Chance-Level Framing):** Neither `FINDINGS_TRACK_B_COMPOSITIONAL_2026-11-30.md` nor `MANUSCRIPT.md` reports random chance baselines (`16.7%` D1 / `12.5%` D2 Joint; `25.0%` D2 MatSubj) in the Tier-2 table, even though **all four Tier-2 comparators sit at or below chance on `test_d2`** (`10.0% / 12.5% / 10.0% / 10.8%`), and on `test_d1` the only comparator clearly above chance (`flat 27.5%`) is the single contrast that fails Holm-6 (`p = 0.078`). *(Crucial Neon Xhigh computational refinement below: running the missing span-deletion-only ablation proves `R_t2_locked` genuinely adds `+10.83 pp` on `test_d2` [`19.17% -> 30.00%`] and `+6.25 pp` on `test_d1` [`27.92% -> 34.17%`], refuting Opus's speculation that the gain is pure span deletion.)*
  2. **`P1-2` (Cross-Repo Top-Level Index Mislabeling of Order-4 Hybrid & Unreceipted Post-Hoc `82.14`):** `coherence-lattice/README.md:14` directly contradicts Track A's `P1-1` closure by labeling our Order-4 arm `"exact Chen–Goodman MKN-3/MKN-4 canonical Gibbs hybrids"` and headlining `"true recursive MKN-4 82.14 -> 76.51 PPL"` without the `"post-hoc"` qualifier; `platonic-manifolds/README.md:86` and `CONVERGENCE_LEDGER.md:34,174` also drop the post-hoc label and use `82.14 -> 76.51` (which implies `76.51` was built on top of `82.14`, rather than on non-standard `85.65` and compared post-hoc against Opus R1's `82.14`). Furthermore, while `82.14` is documented in the archived text audit `audits/OPUS_AUDIT_FIBER_BUNDLE_50K_LM_R1_2026-11-30.md`, no committed recursive MKN-4 code or JSON receipt backs it yet.
- **Independent Adjudication Caught 3 False/Overstated Opus Claims:**
  1. Opus `P2-5` correctly found a real label-collision bug (`2 + (tid % 4)` at `bench_track_b_compositional_algebra.py:1362`), **but Opus's claim that `90.0%` purity is inflated is FALSE**: Cluster 4's majority class is verbs (`3` vs `2` function tokens), so exact 6-class purity is identically `54/60 = 90.00%`.
  2. Opus `P2-12` (helper agent) claimed `CONVERGENCE_LEDGER.md:176` (`15,727` chunk-0 CPU64 parity) and `:183` (`4/4` byte-identical `Agg` figures) are misworded — **both are REJECTED false positives**: `15,727` chunk-0 parity (`<= 5.3e-7`) is directly verified in `OPUS_AUDIT_FIBER_BUNDLE_50K_LM_R1_2026-11-30.md:29` Row 12, and all `4/4` PNGs regenerate byte-identically under `mpl.use("Agg")` (`generate_figures.py:28`, verified in memory).
  3. Opus §5 item 2 conjectured that Tier-2 D2's `30.0%` gain is consistent with pure span deletion without `R_super` — **refuted by our direct ablation** (`apply_r_super=False` drops D2 Joint from `30.00%` to `19.17%`, and D1 Joint from `34.17%` to `27.92%`).

---

## 2. Verified Checks Table (Neon Xhigh Direct Execution)

| # | Check Executed | Method / Target | Result |
|---|---|---|---|
| 1 | `platonic-manifolds` unit & invariant suite | `PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -v` | **43 / 43 PASS** (`1.87s`) |
| 2 | Paper 4 (`v1.0.1`) 1-command verifier | `reproduce.py` inside `papers/04_coherence_capital_gauge_atlas/` | **6/6 live invariants + 7/7 frozen JSON SHA-256 audits PASS** (`0.07s`) |
| 3 | Byte-identity of all 7 frozen JSONs across repos | `sha256` comparison `wayfaring` vs `platonic-manifolds/results/` | **7 / 7 exact byte-identical** (`e59d2079a799`, `3be9eb9a7b90`, `fd9cd6c9878d`, `1efab4d786f0`, `3164dc720492`, `b634ba08b756`, `4bc46958d1c8`) |
| 4 | Provenance SHA-256 digests on disk | Re-hashed every provenance entry in Track A (`7+8=15`) & Track B (`9`) JSONs | **15/15 Track A + 9/9 Track B exact match** |
| 5 | Protected `zero_nn` modules unchanged | `git diff f1182af..745987b -- zero_nn/{coherence_capital,sparse_coherence_capital,procrustes_gauge}.py` | **0 diff bytes** on all 3 modules |
| 6 | Zero `cache/*.npz` committed | `git show --name-only` on `745987b`, `847880c`, `0ebd8d19e` | **0 `.npz`/cache files** in all 3 commits |
| 7 | Zero local path/username leaks in `platonic-manifolds` | Recursive scan of all non-`.git` files for `<local-home>/` and `<user>` | **0 `<local-home>/` hits, 0 `<user>` hits** (`16` sanitized `<local-home>` hits noted in `P2-7`) |
| 8 | Cross-repo `FINDINGS` & `PREREGISTRATION` diffs | `difflib.unified_diff` (`wayfaring` vs `platonic-manifolds`) | Track A `FINDINGS` = **0 lines**; both `PREREG`s = **0 lines**; Track B `FINDINGS` = **32 lines** (solely `<local-home>` → `<local-home>`) |
| 9 | Visual & byte-exact figure verification | `read_file` on all 4 PNGs + in-memory `io.BytesIO` regeneration via `generate_figures.py` (`Agg`) | **4 / 4 byte-identical PNGs** (`900fe6de0445`, `9ca8a5048bf9`, `1bb0db4baf35`, `3dee13e4f2fe`); zero clipped/overlapping labels |
| 10 | Track A Holm-12 Wilcoxon recomputation | Re-ran exact $2^{20}$ DP Wilcoxon + Holm-12 on `per_chunk_nll` | **12 / 12 exact match** (`p`, `p_holm12`, W/T/L, ΔNLL, ΔPPL); base share `98.10%` PPL / `97.99%` NLL / `97.99%` chunk-NLL |
| 11 | Track A `fiber_bundle_lm.py` edge & coupling checks | Solo-vs-batch MKN3/MKN4 parity, `p2=EOS`, unseen token, article preambles, chunk-0 logit ties | **0.0e+00 eval-context coupling**, `max|sum-1| <= 4.44e-16`, `0` val/test preambles (`60`/`60` articles), **0 top-1 / top-5 exact ties** on chunk 0[:2048] |
| 12 | Track B Part B1 Holm-6 + direct-margin adversarial Adam | Recomputed 6 Wilcoxon/Holm-6 p-values; trained `O(56)` commuting oracle + bias directly on `B1-a` order-margin loss | **6/6 exact match** (`1.144e-05`); direct-margin Adam trapped at `max||p01-p10|| = 1.826e-14`, `max|grad| = 1.280e-15` |
| 13 | Track B Part B2 split disjointness & Tier-2 ablation | Checked `40/16` cal vs `40/16` test disjointness + ran missing `apply_r_super=False` Tier-2 ablation | **0 lexical overlap** (`240/240` unique `test_d1`, `120/120` unique `test_d2`); `R_t2_locked` (`||R-I||_F = 2.9004`) adds **`+10.83 pp` D2** (`19.17% -> 30.00%`) and **`+6.25 pp` D1** (`27.92% -> 34.17%`) |
| 14 | Track B Part B3 involution, SV diagnosis & clustered stats | Rebuilt `R_not_hero` in float64; checked `40`-pair clustered Contrast 8 and `40`-frame clustered B3 sentence bootstrap | Float64 word err **`1.736e-15`** (`1.920e-15` all 80) vs `1.002e-07` f32 `Z_concat`; `top-1 SV^2 = 7.36%`, `top-5 = 30.05%`, `4E[(m·q1)^2] = 0.04653 > E[(d·q1)^2] = 0.03005`; pair-clustered Contrast 8 strengthens (`r=0.694`, `p=0.0001`); 40-frame clustered sentence bootstrap preserves all verdicts |

---

## 3. Confirmed Findings (Severity-Ranked `P0 / P1 / P2`)

### P0 Blockers: **0**
None. No causal leak, test contamination, normalization bug, statistical miscalculation, or numerical fabrication was found across any track or repository.

---

### P1 Significant Findings: **2 (Consensus)**

#### **`P1-1` — Track B Part B2-(ii) Tier 2 Omits Random-Chance Baselines Where All Four Comparators Score At or Below Chance**
- **Source:** Opus `P1-1`, independently confirmed & refined by Neon Xhigh.
- **Exact Locations:**
  - `wayfaring/.../FINDINGS_TRACK_B_COMPOSITIONAL_2026-11-30.md:58-60, 168-187, 247` (and `platonic-manifolds/results/FINDINGS_TRACK_B_COMPOSITIONAL_2026-11-30.md` at identical lines)
  - `platonic-manifolds/papers/04_coherence_capital_gauge_atlas/MANUSCRIPT.md:278-288`
- **Code & Mathematical Proof:**
  - In `bench_track_b_compositional_algebra.py:1555-1568`, `test_d1` scores `MatSubj` over `3` in-sentence nouns (`chance = 33.3%`) and `EmbSubj` over `2` nouns (`chance = 50.0%`), giving **Joint In-Sentence chance = `1/6 = 16.7%`**. `test_d2` scores `MatSubj` over `4` nouns (`chance = 25.0%`) and `EmbSubj` over `2` nouns (`chance = 50.0%`), giving **Joint In-Sentence chance = `1/8 = 12.5%`**.
  - `FINDINGS_TRACK_B:153` explicitly displays chance baselines in the **Tier 1** table header (`ch=33.3%`, `ch=50.0%`, `ch=16.7%`, `ch=2.5%`), yet the **Tier 2** table (`:168-174`) and Paper 4 Table 8 (`MANUSCRIPT.md:280-288`) omit them completely.
  - On `test_d2`, **all four comparators score at or below `12.5%` Joint chance** (`flat = 10.0%`, `abelian = 12.5%`, `identity = 10.0%`, `BOW = 10.8%`), and their `MatSubj` scores (`20.0% / 24.2% / 17.5% / 18.3%`) are all below `25.0%` chance. On `test_d1`, `abelian` (`17.1%`), `identity` (`14.6%`), and `BOW` (`20.8%`) hover around `16.7%` chance, while the only comparator clearly above chance (`flat = 27.5%`) is the single Holm-6 contrast that fails (`p_holm6 = 0.0778`).
  - **Neon Xhigh Computational Refinement (Direct Span-Deletion Ablation):** Unlike Opus's speculation (§5.2) that the gain might reduce to deleting clause nouns without `R_super`, our direct in-memory ablation (`apply_r_super=False` with identical `R_t2_out` and `R_t2_in`) proves `R_t2_locked` (`||R_t2_locked - I||_F = 2.9004`) genuinely adds **`+10.83 pp` D2 Joint** (`19.17% -> 30.00%`; `MatS 27.50% -> 40.83%`, `MatO 51.67% -> 76.67%`) and **`+6.25 pp` D1 Joint** (`27.92% -> 34.17%`), likely compensating for the peeler's `80%–86.5%` imperfect span boundaries while still demonstrating that `real_en_npd_folded_O64` clears `12.5%` chance by `2.4×`.
- **Minimal Surgical Fix:** Add explicit chance baselines (`ch=16.7%` D1 / `ch=12.5%` D2 Joint; `ch=33.3%` D1 / `25.0%` D2 MatS; `ch=50.0%` EmbS) to the Tier-2 table headers in `FINDINGS_TRACK_B` (both repos) and `MANUSCRIPT.md` Table 8, plus one sentence in `:60` / `:176` / `MANUSCRIPT.md:278` disclosing that all four `test_d2` comparators sit at or below `12.5%` chance (and on `test_d1`, the sole clearly above-chance comparator `flat = 27.5%` is the one non-significant contrast `p = 0.078`).

#### **`P1-2` — Cross-Repo Top-Level Indices Mislabel the Order-4 Hybrid as "Exact Chen–Goodman MKN-4" and Headline Unreceipted Post-Hoc `82.14 -> 76.51`**
- **Source:** Consensus (independently found by BOTH Neon Xhigh and Opus `P1-2`).
- **Exact Locations:**
  - `coherence-lattice/README.md:14`: `exact Chen–Goodman MKN-3/MKN-4 canonical Gibbs hybrids beating MKN-3 99.47 -> 85.82 and true recursive MKN-4 82.14 -> 76.51 PPL on 20/20 WikiText-103 chunks`
  - `platonic-manifolds/README.md:86`: `beating Chen–Goodman MKN-3 (99.47 -> 85.82 PPL, 20/0, p_holm12 = 2.29e-05) and true recursive MKN-4 (82.14 -> 76.51 PPL, 20/0)`
  - `wayfaring/06_intelligence/coherence_lattice/CONVERGENCE_LEDGER.md:34` (`sync_notes`) and `:174` (`CONV-014` section heading): `99.47 -> 85.82 MKN-3, 82.14 -> 76.51 MKN-4`
- **Proof:**
  1. `zero_nn/fiber_bundle_lm.py:507-516` interpolates the 4-gram level over **raw-count `MKN-3`** (`85.65` PPL), NOT recursive 4-gram continuation counts (`82.14` PPL). Track A `P1-1` (`FINDINGS_FIBER_BUNDLE_50K_LM:66-67, 82, 120-121`, `MANUSCRIPT.md:255-257, 269`, `platonic-manifolds/README.md:95`, `coherence-lattice/PROGRAM_MAP.md:20`) properly relabels this as non-standard 4-gram → raw `MKN-3`, **yet `coherence-lattice/README.md:14` still prints `"exact Chen–Goodman MKN-3/MKN-4 canonical Gibbs hybrids"`**, contradicting Track A `P1-1`.
  2. Writing `82.14 -> 76.51` without the `"post-hoc"` qualifier implies `76.51` was built on top of true recursive `MKN-4` (`82.14`). In reality, `76.51` was built on non-standard `85.65` (`85.65 -> 76.51`, `H12: -9.14` PPL) and compared post-hoc against Opus R1's independent `82.14` (`76.51 vs 82.14`, `-5.63` PPL on `20/0/0`).
  3. While `82.14` is documented verbatim in the archived audit text `platonic-manifolds/audits/OPUS_AUDIT_FIBER_BUNDLE_50K_LM_R1_2026-11-30.md:37,59-63`, it is **not** in any frozen JSON receipt (and `generate_figures.py:53` hardcodes `POSTHOC_AUDIT_OPUS_R1_TRUE_MKN4_PPL = 82.14`), and no recursive Chen–Goodman `MKN-4` implementation exists in `zero_nn/fiber_bundle_lm.py`.
- **Minimal Surgical Fix:**
  1. Update `coherence-lattice/README.md:14`, `platonic-manifolds/README.md:86`, and `CONVERGENCE_LEDGER.md:34,174` to match `PROGRAM_MAP.md:20` and `MANUSCRIPT.md:28`: replace `"exact Chen–Goodman MKN-3/MKN-4"` with `"exact Chen–Goodman MKN-3 and non-standard 4-gram→MKN-3"` and replace `"true recursive MKN-4 82.14 -> 76.51"` with `"Order-4 85.65 -> 76.51 PPL (-5.63 PPL, 20/0/0 vs post-hoc Opus R1 true recursive MKN-4 82.14)"`.
  2. In a future `v0.5.1` release (not editing hashed `v0.5.0` files), optionally archive a small standalone post-hoc verification JSON/script for `82.14` and `513.14` or implement recursive `MKN-4` directly in `zero_nn`.

---

### P2 Minor / Polish Findings: **15 (Adjudicated Consensus)**

| ID | Source | Location (`file:line`) | Verified Issue & Proof | Minimal Surgical Fix |
|---|---|---|---|---|
| **P2-1** | Consensus (Neon + Opus P2-1) | `FINDINGS_TRACK_B:91`; `PREREGISTRATION_TRACK_B:83`; `bench_track_b...:816-820` | `arm_meta` (`bench:816-817`) records `nonab_block_O4x4_dof24` as `24 cont + 4 bin` and `O(16)` as `120 cont + 1 bin`, yet Table line `91` prints `24 cont` while explicitly showing `+ 8 bin` on `O(56)` (`24 cont + 8 bin`). Thus `PREREG:83`'s "Higher-DOF" rests solely on sign bits (though the oracles also carry unconstrained shared `P_in, P_out, Q`, favouring the oracle; also note `O(4)^4` knows the ground-truth coordinate block partition while `O(16)` is basis-free). | Print `24 cont (+ 4 bin)` and `120 cont (+ 1 bin)` in `FINDINGS_TRACK_B:91-92`, and note `O(4)^4`'s block-partition structure next to basis-free `O(16)`. |
| **P2-2** | Opus P2-2 (Confirmed) | `PREREGISTRATION_TRACK_B:113`; `bench_track_b...:2703-2710`; `FINDINGS_TRACK_B:55, 250-257` | `PREREG:113` implies 16 contrasts (`{fb_gauge, npd_rel} × {procrustes, mean} × {Role-100, Nested-60} × {G12, Q14}`), while `bench:2703-2710` tests 8 (`fb_gauge` on Role-100 only, `npd_rel` on Nested-60 only). Undisclosed in §4 Deviations, and `:55` cites `fb_gauge`'s Nested-60 scores beside `0/8` Holm-8. | Add this scope narrowing to `FINDINGS_TRACK_B` §4 Deviations and clarify in `:55` that `fb_gauge`'s Nested-60 scores are descriptive outside Holm-8. |
| **P2-3** | Opus P2-3 (Confirmed) | `bench_track_b...:2327`; `FINDINGS_TRACK_B:250-257` | B3 Contrast 3 pairs hero against `abelian_antonym_shift_fwd` (`η = 0.2`) on a bidirectional metric rather than `abelian_antonym_shift_bidir` (`η = 0.1`). Already disclosed in `:66`, `:233`, and `MANUSCRIPT.md:293`, but omitted from the §4 Deviations list. | Add a 1-line entry in `FINDINGS_TRACK_B` §4 Deviations pointing to `:233`. |
| **P2-4** | Opus P2-4 (Confirmed + Quantified by Neon) | `bench_track_b...:1989, 2161, 2325-2336` | Sentence-level B3 treats `40` frames × `2` directions as `80` independent bootstrap items despite strong within-frame correlation (`r = +0.564` to `+0.822`); at word level, symmetric $R = R^\top$ forces `d_fwd[i] == d_rev[i]` identically (`max|d_fwd - d_rev| = 8.22e-8` f32 floor). **Neon Xhigh verified 40-frame clustered bootstrap preserves every verdict:** `vs_proc p = 0.0001` (`CI [+0.0559, +0.0686]`), `vs_shift_fwd p = 0.1621`, `vs_shift_bidir p = 0.9414`; and 40-pair clustered Contrast 8 strengthens (`r = 0.694`, `p = 0.0001`). | Note the paired-frame structure in `FINDINGS_TRACK_B` §3 and use frame-clustered bootstrap in future runs. |
| **P2-5** | Opus P2-5 (Code Bug Confirmed; **Inflation Claim REJECTED**) | `bench_track_b...:1362` | `2 + (tid % 4)` collides `" the"` (`tid=262 -> 4`) and `" that"` (`tid=326 -> 4`). **However, `90.00%` purity is NOT inflated:** Cluster 4 contains 3 verbs + `[' the', ' that']`, so verbs win majority regardless (`54/60 = 90.00%` exact true 6-class purity!). | Fix label mapping to explicit distinct IDs in any future rerun; no prose correction to `90.0%` needed. |
| **P2-6** | Opus P2-6 (Confirmed) | `PREREGISTRATION_TRACK_B:117, 128-129`; `bench_track_b...:1518-1519, 1648-1686` | Two minor undisclosed B2-(ii) deviations: (a) `Nested-60` (`120` sents) listed in `PREREG:117` is only span-audited (`nested60_span_boundary_audit`) rather than role-decoded in Tier 2; (b) `identity` and `bow` receive fitted orthogonal Procrustes readouts `W_id_t2`, `W_bow_t2` (conservative — helps baselines). | Append both to `FINDINGS_TRACK_B` §4 Deviations. |
| **P2-7** | Consensus (Neon + Opus P2-7) | `FINDINGS_TRACK_B:257` (both repos); `platonic-manifolds/results/FINDINGS_TRACK_B_COMPOSITIONAL_2026-11-30.md:33, 37-42, 48, 275` | `:257` still states `"All Track B artifacts are currently untracked in git"` inside commits `745987b` and `0ebd8d19e`; `platonic-manifolds`'s copy also has 9 dead `file://<local-home>/...` links (whereas Track A's `FINDINGS` uses clean relative paths). | Update `:257` to note artifacts were untracked *at run time* and subsequently anchored in `0ebd8d19e` / `745987b`; replace `file://<local-home>/...` links in `platonic-manifolds` with relative paths. |
| **P2-8** | Opus P2-8 (Confirmed) | `platonic-manifolds/README.md:96`; `CONVERGENCE_LEDGER.md:180` | `"Closes R2-P1-1"` reads stronger than `FINDINGS_TRACK_B:51`, which clarifies B1 does not overturn Fable R2's `93.43%` SRC/ORC witness and isolates non-commutativity within token-tied linear recurrences. | Reword to `"Addresses R2-P1-1 within token-tied linear recurrences"`. |
| **P2-9** | Opus P2-9 (Scoped to `PROGRAM_MAP`) | `coherence-lattice/PROGRAM_MAP.md:20` | Labels the `CONV-014` row `PROVEN (Lean 4) + MEASURED`, even though `CONV-014` itself adds zero new Lean 4 theorems (unlike Paper 4 on `PM README:86`, which unifies `CONV-011`'s 19 receipted Lean theorems). | Clarify `PROGRAM_MAP.md:20` as `MEASURED (Fable 5.2 + Opus 5.5 R2 PASS) + Paper 4 unifying CONV-011 Lean 4 spine`. |
| **P2-10** | Opus P2-10 (Confirmed) | `platonic-manifolds/README.md:86` | Credits `614.41 -> 504.24` standalone zero-count PPL to `"O(128) Procrustes gauge transport"` (should credit Fiber-Bundle `Base ⊕ Fiber` + relaxation) and drops the `"within token-tied linear recurrences"` scope clause on Part B1. | Update line 86 wording to match line 95–96. |
| **P2-11** | Consensus (Neon + Opus P2-11) | `zero_nn/fiber_bundle_lm.py:11-12, 194, 197, 210`; `tests/test_fiber_bundle_lm.py:7`; `papers/04.../README.md:34`; `platonic-manifolds/README.md:92, 138`; `papers/04.../reproduce.py:475-487` | `fiber_bundle_lm.py:11-12` docstring names nonexistent `fit_mkn3_from_train`, `fit_mkn4_backoff_from_train` (actual: `fit_mkn3_eval_tables`, `fit_mkn4_eval_tables`) and `:194,197,210` comments say `float32` while CSR matrices are `float64` *(do NOT edit `fiber_bundle_lm.py` before `v0.5.1` because it is SHA-256 hashed in both Track A JSONs!)*; `test_fiber_bundle_lm.py:7` & `papers/04.../README.md:34` still say bare `MKN-4`; `reproduce.py` checks only positive Track B headlines (not B2-(i)/B3 nulls); `PM README:92,138` lists stale `2,545` Lean nodes vs `2,561`. | Fix doc/test/README wording now (`test_fiber_bundle_lm.py` is unhashed!); defer `fiber_bundle_lm.py` docstring cleanup to `v0.5.1`; optionally add null assertions to `reproduce.py`. |
| **P2-12** | Opus P2-12 (2/4 Confirmed; **2/4 REJECTED**) | `platonic-manifolds/audits/{FABLE_AUDIT_TRACK_B_R1,R2,OPUS_AUDIT_FIBER_BUNDLE_50K_LM_R1,R2}_2026-11-30.md:1`; `wayfaring/.../FABLE_AUDIT_FIBER_BUNDLE_50K_LM_R1_2026-11-30.md` | The four CONV-014 audit files in `platonic-manifolds/audits/` begin with a 1-line CLI sign-in-expiry banner, and `wayfaring@0ebd8d19e` committed a 6-line Fable usage-limit error stub (`FABLE_AUDIT_FIBER_BUNDLE_50K_LM_R1_2026-11-30.md`; kept per user rule not to delete experiment files). *(Opus's other 2 sub-items on `CONVERGENCE_LEDGER:176` & `:183` are REJECTED below.)* | Strip line-1 CLI warnings from `platonic-manifolds/audits/` if polishing before public push; leave wayfaring stub archived (never delete). |
| **P2-13** | Neon Xhigh Exclusive | `track_b_probes.py:336-370`; `FINDINGS_TRACK_B:196` | `FINDINGS_TRACK_B:196` discloses calibration word `"near"` in 2 test frames, but omits **`"final"`** (a `TEST_40` antonym from `("initial", "final")`) inside the `"true"/"false"` test frame (`:339`, `"The final answer in the book was"`) and 5 `NEUTRAL_40` nouns (`bridge`, `river`, `valley`, `harbor`, `ticket` in `:336, 345, 349, 352`). Non-leaking because `R_not` applies solely to the token immediately after `" not"`. | Add `"final"` and the 5 frame nouns to the `:196` hygiene parenthetical. |
| **P2-14** | Neon Xhigh Exclusive | `coherence-lattice/PROGRAM_MAP.md:20` | Lists `B3 exact 4.326e-16 double-negation involution + 1/8 polar selectivity + 4/8 honest cross-domain antonym null`, omitting the `3/8` token-deletion scope passes (`1/8 + 4/8 = 5/8`). | Add `+ 3/8 token-deletion scope (R=I)` to match `platonic-manifolds/README.md:96` and `CONVERGENCE_LEDGER.md:182`. |
| **P2-15** | Neon Xhigh Exclusive | `PREREGISTRATION_TRACK_B_COMPOSITIONAL.md:106`; `generate_figures.py:758, 767` | `PREREG:106` prints `min(i+6, L-2)` (span length 7) vs `min(i+5, L-2)` (span length 6 in `:103` and `bench:1007`); `generate_figures.py:758, 767` matches literal `"Relax (γ=16"` despite dynamically formatting `relax_gamma_14` on `:740`. | Note the prereg typo (do not edit hashed prereg!); replace `"Relax (γ=16"` with `"Fiber Bundle + Relax"` in `generate_figures.py`. |

---

## 4. Rejected Opus 5.5 False Positives & Refuted Speculations (With Proof)

1. **Rejected — Opus `P2-5` claim that Tier-2 calibration purity (`90.0%`) is inflated:**
   - *Opus claim:* `2 + (tid % 4)` collides `" the"` (`262`) and `" that"` (`326`) onto label `4`, `"So the 90.0% purity figure is slightly inflated."`
   - *Direct code proof:* Running `_unsupervised_spherical_clusters` on the exact `60` calibration tokens yields Cluster 4 = `[' the', ' that', ' found', ' called', ' praised']` (`3` verbs, `2` function tokens). Because `3 > 2`, the majority class of Cluster 4 is verbs (`count = 3`) under BOTH the buggy and corrected 6-class labelings:
     - Buggy purity (`bench:1362`): `54 / 60 = 90.00%`
     - True 6-class purity (`distinct labels 2,3,4,5`): **`54 / 60 = 90.00%`** (exact `0.00 pp` inflation).
2. **Rejected — Opus `P2-12` (helper agent) claim that `CONVERGENCE_LEDGER.md:176` (`15,727` chunk-0 CPU64 parity) is misworded:**
   - *Opus helper claim:* Ledger `:176` says `"<= 5.3e-7 CPU64 parity on all 15,727 chunk-0 transitions"` when `bench_fiber_bundle_50k_lm.py` only audited `2,048` transitions.
   - *Direct receipt proof:* `platonic-manifolds/audits/OPUS_AUDIT_FIBER_BUNDLE_50K_LM_R1_2026-11-30.md:29` (Row 12) explicitly reports Opus R1's independent CPU float64 rescoring across **all `15,727` transitions of chunk 0**, with max per-chunk NLL diff `<= 5.3e-7` (`MKN-3 +5.3e-7`, `sa_fb -3.0e-8`, `mkn3_full_fb +1.8e-7`, `mkn4_full_fb -1.1e-7`). The ledger statement is verbatim accurate (adding `"per Opus R1"` is purely optional stylistic polish).
3. **Rejected — Opus `P2-12` (helper agent) claim that `CONVERGENCE_LEDGER.md:183` (`4/4` byte-identical `Agg` figures) is misworded:**
   - *Opus helper claim:* Relied on Opus Paper 4 R2's pre-`Agg`-fix note (`1763 -> 1739 px`) without re-running `generate_figures.py` at commit `745987b`.
   - *Direct execution proof:* `generate_figures.py:28` now enforces `mpl.use("Agg")`, and our in-memory `io.BytesIO` regeneration matches all 4 committed PNGs **byte-for-byte (`4/4` exact SHA-256 match)**: `fig1 = 900fe6de0445`, `fig2 = 9ca8a5048bf9`, `fig3 = 1bb0db4baf35`, `fig4 = 3dee13e4f2fe`. (Only SVG metadata timestamps/clip-IDs vary across runs, as standard in Matplotlib.)
4. **Refuted Speculation — Opus §5.2 conjecture that Tier-2 D2's `30.0%` gain is consistent with pure span deletion without `R_super`:**
   - *Direct ablation proof:* Running `real_en_npd_folded_O64` with `apply_r_super=False` (same `R_t2_out` + `R_t2_in`, omitting only `R_t2_locked`) drops `test_d2` Joint from **`30.00%` → `19.17%`** (`-10.83 pp`; `MatS 40.83% -> 27.50%`, `MatO 76.67% -> 51.67%`) and `test_d1` Joint from **`34.17%` → `27.92%`** (`-6.25 pp`). `R_t2_locked` genuinely drives more than half of the above-chance D2 margin (`10.83` of `17.50 pp`).

---

## 5. Strongest Scientific Strengths & Top Hostile Reviewer Challenges

### Strongest Scientific Strengths
1. **Rare Scientific Candor & Negative-Result Discipline:** Track A (`H3` renorm/relax decomposition, `98.1%` base vs `H8 -0.26` PPL fiber attribution, honest non-standard 4-gram disclosure) and Track B (`0/4` & `0/8` LLM-alignment hero nulls, `R = I` token-deletion exposure of `3/8` B3 passes, `4/8` cross-domain antonym null with spectral diagnosis, explicit Fable R1 out-of-class exceptions for B1) display gold-standard epistemic discipline.
2. **Exact Analytical & Reproducibility Engineering:** `0.0e+00` future and cross-article leakage, `< 1e-15` float64 MKN and canonical 50,257-way Gibbs normalization, `43/43` fast CPU tests, `0.07 s` Paper 4 verifier covering 6 invariants + 7 pinned JSONs, and `4/4` byte-exact `Agg` figures.
3. **Genuine Pure-Physics Language-Modeling Breakthrough (Track A):** Beating exact Chen–Goodman `MKN-3` (`99.47 -> 85.82` PPL, `20/0/0`) and post-hoc true recursive `MKN-4` (`82.14 -> 76.51` PPL, `20/0/0`) at fixed `τ = 1.0` with zero NNs and zero discrete token-ID cache — and showing larger chunk-0 gains on first occurrences (`+0.100`) than repeats (`+0.091` nats) — is a strong, defensible empirical result.

### Top Hostile NeurIPS / ICML / Nature Reviewer Attacks (Next-Step Stress Tests)
1. **True Recursive `MKN-4` + Base-Only Ablation (Track A):** A hostile reviewer will immediately ask: *"You beat your non-standard 4-gram (`85.65`), and beat post-hoc true `MKN-4` (`82.14`) by `-5.63` PPL, but you never implemented recursive `MKN-4` in `zero_nn` nor tested `MKN-4 + Base-Only` vs `MKN-4 + Full Fiber-Bundle`."* **Next step:** Implement recursive Chen–Goodman `MKN-4` in `zero_nn v0.5.1`, lock a fresh pre-run git commit, calibrate `(bb, bf)` cleanly on interior grids (`bb < 4.0`, `bf < 1.0`), and include a `MKN-4 + Base-Only` arm AND a standard unigram-cache / LDA-topic comparator so the continuous sphere base is benchmarked against classic non-neural long-range LMs (Kuhn–De Mori cache, LSA/topic cache).
2. **B1 Empirical Redundancy & Normalization Gap (Track B):** A hostile reviewer will note that `B1` proves an algebraic identity (making 20-seed Wilcoxon `p = 1.14e-5` vacuous against an exact constant `50.0%`), that 1-step anchors already identify $G_k^*$, and that per-step normalization breaks the `B1-b` lock (`62.0%` unseen) so the theorem does not directly constrain the normalized composers in B2/B3. **Next step:** Benchmark non-abelian vs commuting operators under **per-step spherical normalization** with matched continuous DOF and no 1-step anchors (testing compositional generalization from multi-step sequences alone).
3. **B2-(ii) Multi-Bank & 2-Vector Parity + Unsupervised Span Peeling:** `real_en_npd_folded_O64` gets 3 banks (`R_out`, `R_in`, `R_locked`) and 2 state vectors (`h_out`, `h_in`), while `flat` gets 1 bank and 1 vector; meanwhile `U_out · W_in` exact span recovery is only `10%–20%` and 40-way Joint is `0.0%` D2. **Next step:** Preregister Tier 2 with (a) an explicit `span-deletion-only` arm (`apply_r_super=False`), (b) a 2-vector flat comparator, and (c) template/noun-clustered bootstrap.
4. **Exploratory `B ⊕ F_id` Residual-Scale Control (Track B B2-(i)):** Unit-normalizing the tiny orthogonal residual $F_{\text{id}} = \text{norm}(G_{\text{id}} - \langle G_{\text{id}}, B\rangle B)$ amplifies a small positional signal (`cos(G, B) ≈ 0.99`) to equal unit norm before $\sqrt{\lambda^*}$ mixing. Before celebrating `+30 pp` on Role-100, a fresh preregistered test MUST compare against a simple positional-weight / order-residual baseline and check whether the lift survives `Nested-60` and broader syntactic benchmarks.
5. **B3 Selectivity Without Efficacy & Domain-Local Reflections:** Contrast 8 (`p_holm8 = 0.0015`) proves $R_{\text{not}}$ perturbs polar adjectives more than neutral nouns/adjectives, yet moves polar words slightly *away* from their antonyms out-of-sample (`-0.0080`). **Next step:** Test the exact geometric remedy already predicted by `FINDINGS_TRACK_B`: domain-local, midpoint-centered reflections $x \mapsto m_{\text{dom}} + (x - m_{\text{dom}}) R_{\text{dom}}$ evaluated against `R = I` (delete `"not"` only) as a primary preregistered comparator.
6. **Pre-Run Git Commit Provenance:** Anchor every future preregistration to an actual git commit hash *before* executing the benchmark script so external timestamp provenance is indisputable.
