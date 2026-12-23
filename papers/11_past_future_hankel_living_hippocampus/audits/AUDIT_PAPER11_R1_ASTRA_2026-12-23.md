# Paper 11 Round 1 Cold-Start Verification Audit (Verbatim)

- **Reviewer:** Codex GPT-6.3 Astra (`reasoningEffort=high`)
- **Date:** 2026-12-23
- **Mode:** Strictly read-only independent verification of `papers/11_past_future_hankel_living_hippocampus/`
- **Redaction Note:** Local workstation path prefixes in reviewer markdown links have been normalized to repository-relative paths to prevent path leaks; all audit text, verdicts, counts, and SHA-256 fingerprints below are verbatim.

---

The main experimental result holds up. The external memory adapts when facts change, resists short bursts of misinformation, and leaves the underlying language models untouched. The paper also preserves important failures. However, it overstates what the mathematical proofs establish, mislabels an editing success rate, and claims a benchmark victory that a competing method actually wins. These are correctable reporting problems. I recommend revising the manuscript before publication while preserving the existing experiments and receipts.

## Technical Details & Receipts

**Round 1 verdict — NO-GO pending corrections.**

| Severity | Count |
|---|---:|
| P0 | 0 |
| P1 | 6 |
| P2 | 6 |

### P1 — Required corrections

| ID | Finding | Required correction |
|---|---|---|
| P1-1 | `MANUSCRIPT.md:74` and `main.tex:67` attribute the experimental `tanh` update directly to machine-checked Lean results. `Spine.clr` uses the Bessel ratio `I₁/I₀`. The generic commutation theorem assumes equivariance. | Distinguish the verified `Spine.clr` theorem from the experimental `CliffordCLR` implementation. Identify the latter's equivariance as an analytical argument or empirical check unless separately formalized. |
| P1-2 | `MANUSCRIPT.md:57–73` and TeX §2 overgeneralize the Lean results. The proof establishes a normalized Gram fixed point and associated energy minimum, conditional exact reconstruction, and rigidity for a specific diagonal/shift pair up to global sign. It characterizes rank-one collapse without proving its prevention. | Restore positive-rank, normalization, realization and complete-basis premises. Specify the trivial-commutant condition and global-sign ambiguity. Replace “preventing” collapse with “characterizing” collapse. Define minimal MPS bond dimension explicitly. |
| P1-3 | `MANUSCRIPT.md:146` labels `47.5%` as a flip rate. Raw swaps give **19/40 target hits**, but only **9/40 paired original-correct → counterfactual-hit transitions**, or **9/24 = 37.5%** conditional on original correctness. | Relabel the table and Figure 2 as target-hit rates and report the paired transition rate alongside them. CLR and direct replacement match target-hit indicators exactly, while their margins differ. |
| P1-4 | `MANUSCRIPT.md:191`, TeX §5, Figure 3 and the manifest describe a combined independent 12-test family at `p=0.02344`. The driver corrects **six comparisons separately per architecture**. Both architectures reuse the same countries and seeded streams. | State that each architecture passes 6/6 at `0.0234375`. A jointly corrected 12-comparison family also passes, at **0.046875** for every comparison. Remove the assertion that the twelve tests are independent. |
| P1-5 | `MANUSCRIPT.md:208` and `main.tex:140–145` claim first place in every accuracy and amplitude metric. `win5_majority` achieves **0.903776 overall amplitude**, exceeding CLR's **0.900334**. Haar shares CLR's steady and burst donor amplitudes. | Claim leadership in all four reported accuracy metrics. Report the overall-amplitude exception and donor-amplitude ties. The buffered baseline also wins burst and shifted margins. |
| P1-6 | All ten committed receipts explicitly declare `PRELIMINARY / EXPLORATORY`. The manuscript and manifest promote empirical findings to `MEASURED (Audited)`. The supplied audit summary contains summarized verdicts without the verbatim independent reviews required by the repository evidence standard. | Preserve the receipt tier for these measurements or provide the independent audit transcripts and explicit justification for promotion. Historical reviewer verdicts and pre-lock replay hashes cannot be independently established from these receipts alone. |

### P2 — Precision and reproducibility corrections

| ID | Finding |
|---|---|
| P2-1 | Five-model baseline recall is **225/240 = 93.75%**, conventionally rounded to **93.8%**, currently `93.7%` in Markdown and TeX. |
| P2-2 | Rounded-down upper bounds are technically false. Entanglement residual is `9.99200722e−16`, JW residual `5.52278173e−15`, and maximum Procrustes error `9.73149286e−15`. Use approximate equality or outward-rounded bounds `1.00e−15`, `5.53e−15`, `9.74e−15`. |
| P2-3 | Markdown §3.1 introduces uniform before parity but reports parity-first rank, entropy and accuracy. Reverse the introductory order. Distinguish the exact parity-minus-log-two residual from the nonzero floating-point entropy identity residual. |
| P2-4 | Prose rank `191` is the full empirical amplitude matrix rank. The evaluated predictor uses rank `16` and an alphabet of `63` frequent tokens plus `OTHER`. Only `38.095%` of validation tokens belong to the retained vocabulary. Specify this scope and the one-sided hypothesis for `p=0.9999943`. |
| P2-5 | The Brazil→Portugal Llama example has four correct answers, with Portuguese unchanged. Its reported differences are candidate log-probability margins within the injected condition. The saved capital examples establish Rome substitutions but cannot establish that most errors select the nearest training neighbor. |
| P2-6 | `reproduce.py:87` contains the literal workstation username and path prefixes in its denylist. This is the only scanner match. Its default verifier scans receipts only, and `--replay-dryrun` runs H2/H3 despite documenting H1 replay. |

### Independent numerical verification

| Check | Recomputed result | Outcome |
|---|---|---|
| H1 stationary Born / phase-aware WPMI / WFA | 100.00% / 24.27% / 70.31% | PASS |
| H1 WFA negative rates, rank 10 / 7 | 17.578125% / 11.973958% | PASS |
| H1 reversal CLR / fixed-k / frozen | 84.1667% / 77.5000% / 0% | PASS |
| H1 reversal NLL | 0.912133 / 0.902373 / 2.620591 | PASS |
| H1 stationary drift | 2.256926 / 100.354461 | PASS |
| H1 five adjusted tests | 0.01953125 each | PASS |
| H1 prose Born / WPMI / WFA / living NLL | 1.766697 / 1.878538 / 2.020410 / 1.835796 | PASS |
| H1 prose WFA negatives | 271,999 / 1,408,000 = 19.3181% | PASS |
| H1 prose sign-flip tests | 1.90735e−6 / 9.53674e−7 / 0.99999428 | PASS |
| H1 exact alignment / transplant / wrong rotation | 1.08577e−15 / 9.54098e−16 / 0.398777 | PASS |
| H2 CLR / direct mean lift | +4.612328 / +4.634497 nats | PASS |
| H2 positive lifts | 39/40, Gemma Egypt −0.25 | PASS |
| H2 collateral CLR / full swap | 35.8333% / 22.5000% | PASS |
| H3 dry-run adjusted tests | 7.6293945e−5 each | PASS |
| H3 live CLR / buffered majority, Llama | 62.5% / 64.0625% | PASS |
| H3 live CLR / buffered majority, Qwen | 73.4375% / 76.5625% | PASS |
| H3 collateral CLR / full swap | 40.2778% / 19.4444% and 23.6111% | PASS |

Programmatic comparison covered **466 numerical table cells** across Markdown and TeX, with the baseline-recall rounding discrepancy above. All live paired country counts, checkpoint wins, margin signs and reported per-model adjusted values matched.

The Llama Portugal Greek-rumor example, restoration margins, Qwen Brazil Swahili example, Llama Brazil/Portugal consecutive hits, and Falcon underscore artifact all matched the saved generations.

The prose WFA `9.54e−7` receipt field tests negative-score prevalence. Independently recomputing the Born-versus-WFA NLL difference happens to produce the same value.

### Lean verification

**PASS — 21/21 declarations**, including all 15 identifiers cited in Markdown and 11 cited in TeX.

- Verified Foundation revision `ed27b49b32482ef6e32e59a56f8c2878c891894c` using the existing matching checkout.
- Ran Lean `#print axioms` for every manifest declaration.
- Every declaration depends exclusively on `propext`, `Classical.choice`, and `Quot.sound`.
- No `sorryAx` or custom axioms.
- The formal scope corrections above concern manuscript interpretation. The proofs themselves passed this review.

Relevant sources include `Foundation/Rung0_Substrate/HankelRealizationEntanglement.lean:1568`, `Foundation/Rung0_Substrate/HankelRealizationEntanglement.lean:3045`, `Foundation/Rung0_Substrate/Spine.lean:135`, and `Foundation/Rung0_Substrate/LivingLatticeArbitrationAndReciprocalFeedback.lean:1278`.

### Reproducer, manifest and PDF

| Verification | Result |
|---|---|
| Committed receipt bytes, SHA-256 and sidecars | 10/10 PASS |
| Source bundle hashes against recorded Git commits | 10/10 PASS |
| Default venv reproducer | PASS |
| Isolated optional replay and figure regeneration | 11 tests passed, H2/H3 byte parity, all four PNGs identical |
| Separate H1 synthetic replay | `-IB == -IBO`, results match committed synthetic sections |
| Manifest v1 validator with pinned proven declarations | PASS |
| Abstract length | 1,871 / 1,920 |
| Relative files and interactive lab | PASS |
| PDF rebuild | 8 pages, identical extracted layout text and page renders |
| TeX diagnostics | One underfull box, zero unresolved references or compilation errors |
| PDF metadata, text, binary strings and figure PDFs | No workstation path matches |

**Portal integration caveat.** The mother repository’s currently synced Lean snapshot at `473996dcf` contains none of the 21 cited names. Its current validator rejects the manifest as an unknown declaration. The same validator passes using the verified pinned Foundation declarations. Synchronization is needed before portal ingestion.

**Verification limits.** Live GPU inference and the original validation corpus were not rerun. H2 saves four example rows per twelve-swap suite, and H3 saves aggregate collateral retention without the underlying collateral generations. These limits prevent complete raw-row reconstruction of those particular claims.

### Reviewed artifact fingerprints

| Artifact | SHA-256 |
|---|---|
| MANUSCRIPT.md | `942387d49165afb4b8e97422e533272317b8bad2829ef38204b046ca9ed80e0f` |
| main.tex | `96c1e24f8f38c1abf1457d12e632483cf4550e48cbafb21f29cc6ac0b15e66ed` |
| main.pdf | `0ae123ded7e2f5c0a0ccdab401b9a99a6d6de96e9b6980d38c0e9178affcb589` |
| paper.json | `4915783773d51662418b99e8e997a59219e7983ace69481f462b1b6af1eb0575` |

**Disposition:** Correct the six P1 findings and perform a bounded Round 2 verification. The existing empirical results remain useful and reproducible within the stated limits. No new live experiments are necessary to correct these reporting defects.

Strictly read-only review completed. No repository files were modified.
