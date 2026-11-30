Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 3 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Round-2 Adversarial Audit — Track B Compositional Algebra Closure (`v1.1.0`)

**Auditor:** Claude Fable 5.2 · **Date:** 2026-11-30 · **Mode:** read-only. All checks ran in memory on CPU with `PYTHONDONTWRITEBYTECODE=1` (MPS allocated 0 bytes). No file in the experiment directory or in `platonic-manifolds/zero_nn` is newer than the start of this audit, and the 211-byte `FABLE_AUDIT_TRACK_B_R2_2026-11-30.md` placeholder was not touched.

## Overall Verdict: **PASS**

All three Round-1 conditions are met. Every number added in `v1.1.0` matches the JSON or reproduces from the atlas to the printed precision. I found no new P0 or P1. What remains is P2: three Round-1 items that prose cannot close, and five small wording nits.

## Severity table

| Severity | Count | Summary |
|---|---:|---|
| **P0** | 0 | — |
| **P1** | 0 | All three Round-1 P1s closed; no regressions |
| **P2** | 8 | 3 carried over (disclosed, but need a commit or a new run); 5 new wording nits |

## Independent verification

| # | Check | Result |
|---|---|---|
| 1 | 9 SHA-256 digests in the JSON vs disk | **9/9 match.** Results JSON and run log mtime are `01:04:59`, unchanged since the run; `procrustes_gauge.py` is still clean at `f1182af`. |
| 2 | B1 table, contrasts and notes vs JSON | Every cell matches. I recomputed all Bank A and Bank B `max_orth` / `max_comm` and both diff maxima from the 20 per-seed records: 30/30 agree with the summary. |
| 3 | B2-(i) table (9 composers), per-stratum list, Holm-4 and Holm-8 | Every cell matches. |
| 4 | B2-(ii) Tier 1 and Tier 2 tables, including the new `MatO` / `EmbO` columns and 40-way triples | Every cell matches (20 new `MatO`/`EmbO` cells, 30 40-way cells). |
| 5 | B3 sentence table, word-level summary, val sweeps, 8 contrasts | Every cell matches. |
| 6 | Word-level replica from the atlas | Reproduces the JSON hero row exactly (`-0.008000`, top-1 `0.5`, MRR `0.596413`, `0.989326` / `0.966055`), so the replica is faithful. |
| 7 | Sentence-level replica (banks re-solved, 800 val sentences re-extracted) | Hero and `cc_procrustes_gauge` rows reproduce the JSON to 6 decimals. |
| 8 | "`MatObj` is always the final noun" (new explanatory claim) | True in `track_b_probes.py`: `matrix_obj` is `n3` at depth 1 and `n4` at depth 2. |
| 9 | Duplicated SRC/ORC pair, as now quoted | Confirmed: exactly those two sentences are shared between Role-100 and Nested-60. |
| 10 | Tier 2 "top-12 SVD in D = 64, 4×12 + 16" and `k = 6` | Matches the code (`d_e = 12`, `D = 64`, `n_clusters=6`). |
| 11 | Overclaim sweep | No "breakthrough", "exploding", "permanently", "strictly necessary", "exact law", "32 DOF" or "non-morphological" remains. The one "ANY commuting" (line 245) is scoped to the model class in the same sentence. |

## Newly added numbers

| Number in `v1.1.0` | Source | Result |
|---|---|---|
| Bank B `max_comm`: `6.612`, `6.616`, `1.049e-14`, `1.034e-13`, `1.198e-13` | JSON | Match |
| Bank B `max_orth`: `4.862e-15`, `8.045e-15`; ceilings `1.387e-14`, `1.527e-13` | JSON | Match |
| `MatO` / `EmbO`, e.g. NPD `82.5%` / `63.3%` (D1), identity `97.9%` / `94.2%` | JSON | Match |
| Float64 word double-negation error `1.736e-15` (40 words) | Atlas | Reproduced: `1.736e-15` |
| Same, all 80 words: `1.920e-15` (not in Round 1) | Atlas | Reproduced: `1.920e-15` |
| As-coded value `1.002e-07` and its float32 explanation | Atlas | Reproduced; a no-op also gives `1.002e-07` |
| No-op 80-way retrieval `47.50%` / `68.75%` / `0.578522` (top-5 and MRR not in Round 1) | Atlas | Reproduced: `0.475` / `0.6875` / `0.578522` |
| `pairwise_flip_acc_bidir_80 = 0.0%` for every arm | JSON | Match (all 5 word-level arms); the no-op also gives `0.0` |
| Delete-only identity row: all zeros, double-negation error `0.0` | Recomputed | Exactly `0.000000`; max per-item abs value is `0.0` |
| Delete-only deltas, contrasts 1–7: `+0.063155`, `+0.000685`, `+0.001855`, `+0.011479`, `+0.025070`, `+0.000689`, `+0.000148` | JSON arithmetic | All seven equal minus the comparator's JSON value |
| Identity vs `cc_procrustes_gauge`, `p = 0.0001` | Recomputed | `+0.063155`, CI `[+0.0583, +0.0678]`, `p = 0.0001` |
| Hero vs identity `-0.000725`, `p = 0.19` | Recomputed | `-0.000725`, CI `[-0.001812, +0.000271]`, `p = 0.186` |
| Identity vs GPT-2 / Qwen `p = 0.0001` | Not re-run | Deltas are exact from the JSON; the p-values are quoted from Round 1 |
| Exception A/B figures, post-hoc CIs, `49` adjectives `0.9838`, 1,000-step oracle figures | Round-1 report | Quoted verbatim; not re-run this round |

## Disposition of Round-1 findings

| ID | Round-1 finding | Disposition | Evidence |
|---|---|---|---|
| **P1-1** | B1 "ANY commuting family" scope | **CLOSED** | Lines 51, 73–83 and 245 are scoped to position-independent token-tied operators under an exactly linear recurrence with a shared readout. Both exceptions are stated with the Round-1 numbers, and the non-transfer to normalised composers is explicit. Law 1 now reads "necessary within". |
| **P1-2** | `fb_identity` overstated; one false sentence | **CLOSED** | False sentence deleted; the five counter-examples are listed and all match the JSON. Role-100 lift is reported with its CI as an uncorrected exploratory hypothesis; the drift mechanism is labelled an untested conjecture. Tiny nit: line 56's "`p = 1.0` vs `cc_ordered_uv_unif`" omits the G12 qualifier that line 147 has. |
| **P1-3** | Three B3 passes also passed by `R = I` | **CLOSED** | Identity row added (line 207), contrasts 1, 4, 5 relabelled as a token-deletion effect, headline restated as 1/8 + 3/8 + 4/8 in all four places. Independently reproduced (see above). |
| P2-1 | Artifacts untracked in git | **DISCLOSED, STILL OPEN** | Deviation 7 states it. `git status` still shows every Track B file as untracked. |
| P2-2 | "Zero modifications" not literally true | **CLOSED** | The claim is gone; the 18 files and the dirty `zero_nn/__init__.py` are disclosed. Still dirty today, with `fiber_bundle_lm.py` untracked. |
| P2-3 | Unhashed dependencies; constant `device_enforced` | **DISCLOSED, STILL OPEN** | All five dependencies are named. Hashes can only be added at the next run. |
| P2-4 | Six unflagged deviations (a–f) | **CLOSED** | All six appear in deviations 2–5. |
| P2-5 | Contrast 3 uses the forward-tuned shift | **CLOSED** | Both shifts are in the table; contrast 3 and line 66 cite `-0.000662`. |
| P2-6 | Word-level double-negation gate fails as coded | **CLOSED** (prose) | Failure and cause disclosed at lines 63 and 221; true values reproduced. The script comparison is unfixed and folds into the next-run item. |
| P2-7 | Tier 2 controls | **DISCLOSED, STILL OPEN** | Bank count, fixed-basis abelian arm, first/last-noun positions and `MatObj` are all disclosed and tabulated. The span-deletion-only arm needs a new run. |
| P2-8 | Five B1 nits | **CLOSED** | "24 cont + 8 bin", oracle-convergence caveat, Bank B maxima, `1.387e-14`, and the p-value floor are all in place. |
| P2-9 | Ridge λ at bottom grid edge; EmbSubj near chance | **CLOSED** (disclosure) | Stated at lines 59 and 163 (`14/14` fits). Extending the grid needs a new run; folded into the P2-7 item. |
| P2-10 | Hygiene and wording | **CLOSED**, one caveat | Duplicate pair, Latinate alternations, "near", no-op baseline and flip accuracy are all added and verified. Caveat: "the positive overlap control was executed pre-run" has no artifact behind it; only the Round-1 `50/50` control is evidenced. |

## New Round-2 findings (all P2, wording only)

| # | Finding | Where | Fix |
|---|---|---|---|
| R2-P2-1 | The delete-only column is "identity minus comparator" for contrasts 1–7, but the contrast-8 cell shows `0.000000`, which is the identity's own selectivity. On the column's definition it is `+0.001006`, because the random arm's selectivity is `-0.001006`. No verdict changes. | Line 238 | Print `+0.001006` or mark the cell "n/a (selectivity = 0)" |
| R2-P2-2 | `p_holm8 = 0.0015` is attached to "both neutral nouns and non-polar adjectives". The Holm-8 value belongs to the neutral-noun contrast only. The non-polar-adjective figure is Round 1's uncorrected post-hoc `p = 0.0015`, the same number by coincidence. Line 64 has it right. | Line 248 | Split the two p-values and label the second "post-hoc, uncorrected" |
| R2-P2-3 | The flip-accuracy explanation is loose. It says a rank-1 reflection changes cosine by `~0.02–0.05`, but the listed arms include the additive shift, and the actual self-cosine changes run from `0.005` to `0.077`. The real reason is that the metric compares against self-similarity (`0.92–0.995` after any arm) while raw test antonym cosine averages `0.567` (max `0.898`), so it is zero for any small perturbation, including no operator. | Line 220 | State that the metric is uninformative by construction |
| R2-P2-4 | "All remediated here" and "closing P2-1..10" overstate four items that are disclosed but not fixed (P2-1, P2-3, P2-7, P2-9). | Lines 28, 42 | "Remediated or disclosed" |
| R2-P2-5 | "Cannot be achieved by a single origin reflection" is stronger than the evidence. The hero reflection does invert in-sample (`+0.024565` on `cal_60`) and fails only on transfer (`-0.002129` val, `-0.008000` test); a reflection fitted on the test pairs reaches `+0.034466` there. This wording was not flagged in Round 1, so it is not counted as a regression. | Lines 66, 248 | Say that a 60-pair reflection axis does not transfer to unseen pairs |

## Residual open items

1. **Commit the Track B artifacts** (prereg, probes, bench, JSON, log, Findings, both audits) so the hashes are anchored to a commit; record the commit in the next run's JSON.
2. **At the next run:** hash the five unhashed dependencies, record the observed device, and compare the word-level double-negation check against the float64 `[U/√2, W/√2]`.
3. **New experiments, if the claims are to be strengthened:** a span-deletion-only Tier 2 arm, an extended ridge grid, and a fresh preregistered test of the Role-100 `B ⊕ F_identity` hypothesis.
4. **Five wording nits** above (R2-P2-1 to R2-P2-5). None blocks PASS.

Process notes: the session was in plan mode, but the audit is itself read-only, so I ran it directly and wrote no plan file, in line with your no-files instruction. I did not run the `agent_context_sync.sh` / `agent_registry_check.sh` scripts named in the repo's `CLAUDE.md`, because they may write files.
