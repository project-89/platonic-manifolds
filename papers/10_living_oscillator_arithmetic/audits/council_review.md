# Paper 10 — Three-Seat Review Council Audit Log (`audits/council_review.md`)

**Paper:** *How Numbers Become a Living Oscillator Lattice: Non-Abelian Gauge Geometry, Self-Starving Lies, Emergent Logarithms, and the Ramanujan–Cyclotomic Horizon* (`papers/10_living_oscillator_arithmetic/`)  
**Review Scope:** Draft `v0.1.0` → Revised `v0.2.0` (`MANUSCRIPT.md`, `README.md`, `paper.json`, `reproduce.py`, `generate_figures.py`, and all 4 rendered PNG + SVG figures)  
**Council Mode Note:** Because cross-provider MCP delegation tools were absent in the paper-integrator subagent context, all three independent cold-start Council seats were convened natively (`define_subagent` / `invoke_subagent`) in parallel with strictly isolated editorial, naive-reader, and adversarial fact-checking mandates (zero file modifications by any reviewer seat).

---

## Plain-English Summary of the Council Review

The three-seat Council reached a strong consensus on draft `v0.1.0`:
- **What worked immediately:** Sections 1–2.1 (the wooden box of clay tokens, lie-corrupted cards, prime amnesia, the `+1` vs. `×2` tuning fork, and the four everyday physical pieces), the dining-table collapse analogy, the seven-act failure-driven detective arc, the cryptographic receipt chain (`26/26` SHA-256 digests), and the unsparing honesty of keeping all seven strict mixed verdicts in full view.
- **What needed fixing before freezing `v0.2.0`:**
  1. **Seat 3 (Adversarial Fact-Checker)** caught **5 blocking factual/citation/manifest slips** (`P0-1..P0-5`) plus **8 guardrail/precision gaps** (`P1-1..P1-8`) and **7 minor polish items** (`P2-1..P2-7`)—all introduced while compressing seven large suites into one manuscript (none indicating any defect in the underlying experiments or Lean proofs).
  2. **Seat 1 (Narrative, Voice & Abstract Editor)** flagged abstract overcrowding and an epistemic/modulus attribution blur, lab-notebook drift in Acts 3–7 (`POST_RUN_REVIEW.md`, raw Python keys, seed IDs), three subtle mathematical/metaphor precision slips ($S^5 \subset \mathbb{R}^6$, coat vs. chairs heading, $\mathbb{F}_7$ spin-reversal parity), missing Act bridges & closing perspective, missing figure captions, and visual text collisions in Figures 1–4.
  3. **Seat 2 ("Hold My Hand" Naive Human Reader)** identified the exact moments where a smart non-specialist's mental movie paused—most critically, that draft `v0.1.0` never explained **how answers are read back out of the compass arrows**, skipped tiny concrete worked examples for 6D clock-plane shuffling, the 3-line $\lambda_p = \log p$ algebra, 2D-to-1D spontaneous flattening, Galois watch-speed loops, and combination-lock tensor multiplication, and left raw Python keys on Figure 3C and `Arch`/`W_sh` on Figure 2B.

Every single `P0`, `P1`, and substantive `P2` finding from all three seats was resolved in **`v0.2.0`**, followed by a targeted Round-2 verification pass with Seat 3 confirming `0 P0 / 0 P1` remaining.

---

## Seat-by-Seat Findings & Exact `v0.1.0 → v0.2.0` Resolutions

### Seat 1 — Narrative, Voice & Abstract Editor (`council_narrative_editor`, read-only)

| ID | Severity | Finding in `v0.1.0` | Resolution in `v0.2.0` |
|---|---|---|---|
| **S1-1** | `P0` | Abstract sat at `1,903` chars (close to `1,920` limit), packed internal lab tags, fused noiseless `Aff+(R)` theorem with noisy 25%-lie recovery, and blurred `Z_210` (`98.4%`) vs. `Z_70` (`+18.0 pp`) attribution. | Rewrote Abstract (`1,867` chars ASCII / well under `1,920`), separating algebraic theorem from noisy recovery, attributing `98.4% vs 3.1%` strictly to `Z_210` and `+18.0 pp` to `Z_70`, updating to exact `379×`, and removing lab-log clutter. |
| **S1-2** | `P1` | Acts 3–7 slipped into lab-notebook tone (`POST_RUN_REVIEW.md`, `0 P0 / 0 P1`, `-B -O`, raw code keys `hcos`, `mcos`, `W_r`, `jump_dF_spawn_reaw`, `stay_kick_reaw`, parenthetical `(R-X*)` in chapter titles). | Cleaned chapter titles, moved audit/replay metadata to Section 9, replaced raw variable names in narrative prose with plain English, and consolidated Section 5.2's suite progression into a clean 3-row table. |
| **S1-3** | `P1` | Missing bridges across Acts 4→5→6→7 and no Closing Perspective after Section 8. | Added foreshadowing bridge at end of Section 4, smooth openings for Sections 6 & 7, and a 2-paragraph Closing Perspective returning to Section 1's wooden box of clay tokens. |
| **S1-4** | `P1` | Four metaphor/math slips: `$S^{D-1}$` called "$D$-dimensional sphere", "Five-People-in-One-Coat" heading over a 3-per-chair dining table, `×3`/`×5` parity on $\mathbb{F}_7$ attributed to plane permutation rather than spin-direction reversal, and missing tensor-sphere analogy. | Corrected to "unit sphere $S^{D-1} \subset \mathbb{R}^D$", retitled Section 4.1 "The Stacked-Chairs Illusion," fixed `×3`/`×5` spin-reversal mirror-twist wording, and added the combination-lock overlap-product analogy in Section 7.1. |
| **S1-5** | `P1` | Visual collisions in Figures 1–4 + missing publication captions below embedded images. | Fixed every visual defect in `generate_figures.py` (verified via PNG inspection) and added complete italicized `Figure 1–4` captions directly beneath all four embedded figures. |
| **S1-6** | `P1` | Subtle hype verbs (`crushed`, `astonishing`, `mathematical shock`, `unstoppable`), hook overclaim (`sprout fresh dimensions`), and compliance-annex Section 8.2 title. | Dialed back verbs to calm scientific restraint, refined Hook to "absorb new primes without forgetting the old" & "shared dials", retitled Section 8.2, and deduplicated repeated caveats. |
| **S1-7** | `P2` | `README.md` Plain-English Summary packed specialist codes; minor notation consistency (`b_a`, front-matter clutter). | Rewrote `README.md` Plain-English Summary in true everyday language; harmonized `g_a(z) = e^{\lambda_a} z + (b_a, 0)` and cleaned front matter. |

### Seat 2 — "Hold My Hand" Naive Human Reader (`council_naive_reader`, read-only)

| ID | Severity | Conceptual Gap / Jargon Ambush in `v0.1.0` | Resolution in `v0.2.0` |
|---|---|---|---|
| **S2-1** | `P1` | Never explained **how answers are read back out** of settled compass arrows to answer `B(A(◆)) = ?`. | Added a dedicated plain-English Readout Box at the end of Section 2.1 AND a readout line in Figure 1 Step 4. |
| **S2-2** | `P1` | Missing concrete mental movies for: (a) 6D clock-plane shuffling (`F_7 ×2`), (b) why plane stretching forces $\lambda_p = \log p$ and hidden zero $u_0$, (c) why open beads live on a 2D tabletop `(x, y)` (`max|y|`), (d) two-room adelic communication, (e) Galois watch-speed loops, and (f) why `∑(p_j-1)` gave `13` while ambient space was `14D`. | Inserted all six compact micro-bridges directly where each concept first appears: the 3-wristwatch $\mathbb{F}_7$ walkthrough (Sec. 3), 3-line elementary algebra for $\lambda_2 = \log 2$ & shared center $u_0$ + 2D tabletop explanation (Sec. 5.1–5.2), two-room picture (Sec. 5.3), watch-speed loop & combination-lock product-of-overlaps explanation + `+1` parity-axis explanation (Sec. 7.1). |
| **S2-3** | `P1` | Unexplained notation & vocabulary ambushes: `CLR` never spelled out, `SO(D)` vs `O(D)`, dot product `⟨a, b⟩` = cosine (`max_cos ≥ 0.95` = $18^\circ$, `0.999999` = $0.08^\circ$), `∘` right-to-left & `S^p`, `0 sorry`, `world/replicate/gate/pp`, `b_p` vs `c_p`, `γ_d/β` vs `τ`, `Archimedean`. | Spelled out `CLR` = Coherence Learning Rule, added warm inline glosses at first appearance for every symbol/term, and eliminated `b_p/c_p` and `γ_d/β` vs. `τ` notation drift. |
| **S2-4** | `P1` | Figure jargon & typos: Figure 1 `K* ≈ 1.39` vs. text `1.47427`, raw ASCII math, premature Step 4 fraction dump; Figure 2B `Arch` and `W_sh`; Figure 3C raw Python keys (`spawn_reaw`, `stay_kick_reaw`, etc.); Figure 4C double-plus `+ +` typos. | Labeled Figure 1 Step 3 `K*(c=0.98) ≈ 1.39` with caption linking to `K*(c=1) ≈ 1.474`, upgraded Steps 2 & 4 to clean mathtext and plain-English preview, replaced `Arch`/`W_sh` in Fig 2B and all Python keys in Fig 3C with plain English, and fixed both `+ +` typos in Fig 4C. |

### Seat 3 — Adversarial Scientific, Lean 4 & Receipt Fact-Checker (`council_adversarial_verifier`, read-only audit)

| ID | Severity | Verified Ground-Truth Discrepancy in `v0.1.0` | Resolution in `v0.2.0` |
|---|---|---|---|
| **S3-P0-1** | `P0` | `MANUSCRIPT.md:132` cited `60/60 worlds` on R-X9 Gate 4 preserved-vs-scrambled accuracy; `report.json` records **`57W / 2L / 1T`** (`57/60` wins; `60/60` was byte-identical fork custody). | Fixed Section 3 to `57/60 wins (57W / 2L / 1T across n = 60 worlds; 60/60 byte-identical fork custody)`. |
| **S3-P0-2** | `P0` | `MANUSCRIPT.md:225` attributed R-X12 Gate 4 `19/20 (p = 2.0e-5)` to held-out accuracy & `lam_err`; archived `verdict.json` shows `19/20 (exploratory p = 2.00e-5)` is **corrupted transverse flatness `max|y|` (`0.00651` vs `0.01516`)**, while held-out (`4W/1L/15T, p = 0.188`) and `lam_err` (`11W/9L, p = 0.412`) were non-significant. | Corrected Section 5.2 table to attribute `19/20 (exploratory p = 2.00e-5)` strictly to corrupted `max|y|` and report held-out & `lam_err` contrasts accurately. |
| **S3-P0-3** | `P0` | `MANUSCRIPT.md:342` & `paper.json:96` blended Huber ratios across three gates (`4.86×` on R-X9 G3, `31.5×` on R-X10 G3, `12.8×` on R-X10 G5; `2.36×` mean / `14.1×` median on R-X9 G3) and grouped `huber_irls_procrustes` with `huber_flow` (`97.54%/99.25%`) though IRLS trailed badly (`64.68%` / `81.70%`). | Separated `huber_flow` and `huber_irls_procrustes` cleanly with exact per-gate lie-weight and mean/median relation-error ratios in both `MANUSCRIPT.md` Section 8.2 and `paper.json`. |
| **S3-P0-4** | `P0` | `MANUSCRIPT.md:218` cited non-existent `affine_gauge_invariance_of_log_scale` instead of `PrimeTower.lean`'s exact verified `affine_full_gauge_invariance_of_log_scale`. | Corrected theorem name in Section 5.1 and Table 9.1. |
| **S3-P0-5** | `P0` | `paper.json` & `README.md` referenced `audits/council_review.md` before the file existed on disk (`ENOENT` under `paper_manifest.mjs`). | Created and committed this complete `audits/council_review.md`, updated `paper.json` verdict, and added an audit-file presence check to `reproduce.py`. |
| **S3-P1-1** | `P1` | Universal "zero clamps" contradicted early numerical bond floors (`1e-9`/`1e-12`) in `R-X9–R-X11`; missing Lean-to-Python numerical bridge note. | Scoped strictly unclamped live runs to `R-X12–R-X15` and added explicit Lean-to-Python numerical bridge box in Section 2.2. |
| **S3-P1-2** | `P1` | `beta12_horizon_separation_rx14_ladder_vs_210` misattributed to `PrimeCyclotomicHorizon.lean` instead of `PrimeLadderPhase.lean`. | Attributed `beta12_horizon_separation_rx14_ladder_vs_210` to `PrimeLadderPhase.lean` and `ramanujan_shatters_beta12_horizon_on_z210` to `PrimeCyclotomicHorizon.lean` in Section 7.1 and Table 9.1. |
| **S3-P1-3** | `P1` | Table 9.2 preamble stated `ARCHIVE` is a direct child of `PIN` for all 7 suites (R-X9 has 1 intervening unrelated commit with zero scoped diff). | Updated Section 9.2 preamble to `descending from PIN with zero scoped code diff; direct child ARCHIVE^ == PIN for R-X10–R-X15`. |
| **S3-P1-4** | `P1` | Overlapping world counts written as `n = 28 + 20` (R-X11) and `n = 20 + 20` (R-X13). | Clarified explicitly in Section 5.2 table (`28` unique worlds = `8` clean + `20` corrupt reused in fork; `20` unique open worlds reused in fork). |
| **S3-P1-5** | `P1` | R-X9 empirical heading mixed `MEASURED (Audited)` with `PRELIMINARY / EXPLORATORY` (retains `PRELIMINARY / EXPLORATORY` per R-X9 `POST_RUN_REVIEW.md:280`). | Labeled R-X9 cleanly as `PRELIMINARY / EXPLORATORY` (audited) in Section 3 and Table 9.2, reserving `MEASURED (Audited)` strictly for `R-X11–R-X15`. |
| **S3-P1-6** | `P1` | Omitted R-X10 Gate 3 (`huber_irls_procrustes` `p_Holm = 0.0604`) and Gate 5 (`tukey_flow` `p_Holm = 0.283`, `huber_flow` rel err `p_Holm = 0.0310`) failing checks in Section 8.1 and Figure 4C. | Restored all omitted R-X10 failing checks in Section 8.1 and Figure 4C (and added R-X14 Gate 4 to Figure 4C). |
| **S3-P1-7** | `P1` | Overstated R-X12 Gate 4 clean sideways-fold "cure" without disclosing matched uncooled R-X11 clean parity (`2.39e-7` vs `3.34e-7`, `p = 0.945`). | Disclosed clean parity explicitly in Section 5.2 table and credited the statistically supported gain to corrupted flatness (`19/20`, exploratory `p = 2.00e-5`). |
| **S3-P1-8** | `P1` | `paper.json` `evidence_tiers` listed 4 tiers vs. 5–6 in `MANUSCRIPT.md`. | Synced all 6 tiers across `MANUSCRIPT.md` and `paper.json` (ending on `"MEASURED (Audited)"` so `paper_manifest.mjs` resolves badge class `measured`). |
| **S3-P2-1..7** | `P2` | Fig 4C border overflow & `+ +` typos; unrounded `W_sh` ratio `379×` (`379.18×`) & exploratory tags on `p = 1.74e-13` and R-X12 Gate 3 `p = 2.0e-5`; Lean theorem scope precision (`primorial_tower_chebyshev_infonce_law` single-step + `k >= 2` on Ramanujan ceiling); secondary R-X9/R-X10/R-X14 caveats; Fig 3 visual tweaks; explicit `42 + 874 = 916` world breakdown. | All 7 minor precision items fixed cleanly across `MANUSCRIPT.md`, `README.md`, `paper.json`, and `generate_figures.py`. |

---

## Round-2 Targeted Verification Pass (Seat 3)

- **Reviewer:** Seat 3 (`council_adversarial_verifier`, strictly read-only)
- **Disposition:** **`PASS` (`0 P0 / 0 P1 / 0 blocking P2`) — Approved for `v0.2.0` freeze (`status: "draft"`).**
- **Verified Checks:**
  - All `5/5` R1 `P0` defects (`P0-1..P0-5`), all `8/8` R1 `P1` guardrail gaps (`P1-1..P1-8`), and all `7/7` R1 `P2` items verified closed across `MANUSCRIPT.md`, `README.md`, `paper.json`, `reproduce.py`, `generate_figures.py`, and all 4 rendered PNG figures.
  - `30` cited theorem-name occurrences (`27` distinct Lean 4 declarations) in `MANUSCRIPT.md` matched upstream `Foundation` (`18f6765b378f`) and local `*_proof/receipt.json` files verbatim; all newly added conceptual math bridges ($\mathbb{F}_7$ 3-wristwatch example & spin-reversal parity, $\sum(p_j-1)+1$ ambient dimensions, $\arccos(0.999999) \approx 0.08^\circ$ / $\arccos(0.95) \approx 18^\circ$, 3-line $\lambda_p = \log p$ & $u_0$ derivation) verified exact.
  - `python3 -B papers/10_living_oscillator_arithmetic/reproduce.py`: **`PASS` (`0.052 s`)**; `check_large_blobs.py`: **`PASS` (`0 files > 10 MiB`)**; raw-byte path-leak scan across all `14` files (including PNGs/SVGs): **`PASS` (`0` leaks)**; direct `site/scripts/paper_manifest.mjs` (`validatePaper`) simulation with `status: "preprint"` + Foundation branch `18f6765b378f` registry: **FULL PASS**.
  - Cosmetic `P2` polish noted in R2 (moving `$p = 8.6 \times 10^{-6}$` ahead of `379× cleaner shared springs` in Figure 2B's callout box so the rescue $p$-value sits adjacent to the rescue claim) applied before final commit.
  - **Future Preprint Promotion Note:** Before promoting `status` from `"draft"` to `"preprint"` for public portal ingestion, sync Foundation branch `research/faithful-gauge-coherence-capital` (`18f6765b378f`, `FaithfulGaugeCoherenceCapital.lean`, 8 theorems) into `coherence-lattice/site/src/data/lean_foundation.json`.

---

## Round-3 Cross-Provider Multi-Family Review (`v0.2.0 → v0.3.0`)

To eliminate single-family reviewer blind spots, two additional cold-start cross-provider seats audited `v0.2.0` (`69703901291d`) in parallel (strictly read-only):

### Cross-Provider Seat A — Claude Opus 5.5 (Voice, Abstract & Human Hand-Holding)
- **Findings (`8 P1` + `P2` before/after figure & polish):**
  1. Replaced telemetry-dense abstract with a jargon-controlled `<= 1,920`-char abstract using honest all-cohorts `1 in 348` collapse rate, zero undefined symbols/study codes, and explicit room-only framing for $\mathbb{Z}_{210}$.
  2. Added Section 2.1 (*"Why 'Oscillator'? What a Number Is Inside the Lattice"*) explaining coupled clock phases immediately up front and changed the worked $\mathbb{F}_7$ example from token `1` (where `1 + 1 = 1 × 2 = 2`) to token `3` (`(3, 6, 5) → (4, 1, 2)` under `+1` vs. `(6, 5, 3)` under `×2`).
  3. Built **Figure 2 (`fig1b_settled_lattice_before_after.{png,svg}`)** plotting real archived settled crystals (`R-X14` seed `700058` `1×` watch plane at `11.98°/step` and `R-X13` seed `600106` straight `{1..30}` line `R² = 0.9999`, `max|y| = 3.0 × 10⁻⁵`, pinned hidden zero `0`, and recovered `log p` zoom dials) directly against `t = 0` random clouds.
  4. Clarified the `e^λ` logarithmic-dial skeptic point (Section 5.1), the `InfoNCE` naming point (Section 2.2), plain-English control glossary (Section 3), plain equation gloss/skip signpost (Section 2.3), plain-English Section 4.3 conditional-proof gloss, room-only framing in Section 7.2, watch-speed = character gloss in Section 7.1, and `added` vs. `replaced` lies in `README.md`.
  5. Executed calm scientific voice pass: reduced exclamation marks across `MANUSCRIPT.md` to `0`, softened hype adjectives (`shatter / breakthrough / decisive / spotless / striking`), renamed Section 7 to *Escaping the Stacked-Ring Horizon*, tightened Section 8.3's closing perspective (changing `"has now proven"` → `"has now shown"`), and shortened the paper title.

### Cross-Provider Seat B — Codex GPT-6.3 Astra (Adversarial Scientific, Lean & Receipt Audit)
- **Findings (`0 P0 / 6 P1 / 4 P2` — all `10/10` closed in `v0.3.0`):**
  1. **P1-1 (Excess InfoNCE sensor):** Updated Section 6.1 and Abstract to identify the `20/20` prime-arrival jump accurately as **excess InfoNCE above the single-self-match baseline** (since normalized per-site InfoNCE is invariant under uniform replication).
  2. **P1-2 (Strict InfoNCE condition):** Added Lean's exact condition $(N - 1)e^{\beta(c_{\max} - 1)} < m - 1$ (`FaithfulGaugeCoherenceCapital.lean:618`) in Section 4.1 and changed `"forbids collisions"` → `"penalizes collisions"` across text and Figure 1.
  3. **P1-3 (Mean of per-world maxima vs. cross-world maximum):** Labeled `0.2739`, `0.4270`, and `0.5019` in Section 7.2 explicitly as **mean per-world maximum distinct overlap** alongside the actual cross-world maxima (`0.4281`, `0.5379`, and `0.6140`, noting `4/16` individual $\mathbb{Z}_{210}$ worlds exceeded `0.55` while the pre-registered mean `0.5019 <= 0.55` passed).
  4. **P1-4 (Exploratory Galois pruning scope):** Scoped `galois_orbit_closure_lower_bound` strictly to invariant character supports and labeled the proposed random-start jamming / CLR pruning mechanism explicitly as `PRELIMINARY / EXPLORATORY`.
  5. **P1-5 (Complete negative ledger):** Clarified `R-X11` Gate 3 **passed `7/7`** (exploratory `40.3 pp` gap), restored omitted `R-X11` Gate 2/6 (`p_Holm = 0.0547`) and `R-X12` Gate 2/6 (`p_Holm = 0.9453`, `0.254`) strict misses, restored `R-X13`'s `z30_vs_fixed_gd05` mean-gain & positive-CI misses, and added `R-X13`'s `0.40703308` ($\mathbb{Z}_{42}$) conditional bound across `MANUSCRIPT.md` and `paper.json`.
  6. **P1-6 (Honest reproducer scope & extended verification):** Narrowed Section 9.3 and `README.md` to accurately describe `reproduce.py` as a fast spot-check verifier AND extended `reproduce.py` to independently recompute the `916` world total and `0/312` (`1/348`) collapse counts directly from the archived raw JSON files.
  7. **P2-1..4:** Fixed `paper.json` `R-X15` bound range (`0.3471-0.8705`), labeled `R-X9` `96.60%` as composite arithmetic score (`94.72%` add, `97.22%` mult, `97.86%` comp) and rounded `AUROC` to `0.9885`, documented Python 3.11+ / NumPy / SciPy / Matplotlib prerequisites in `README.md`, and clarified `30` occurrences / `27` distinct declarations above.
