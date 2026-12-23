# Paper 11 Round 2 Bounded Verification Audit (Verbatim)

- **Reviewer:** Codex GPT-6.3 Astra (`reasoningEffort=high`)
- **Date:** 2026-12-23
- **Mode:** Strictly read-only bounded Round 2 verification of `papers/11_past_future_hankel_living_hippocampus/`
- **Redaction Note:** Local workstation path prefixes in reviewer markdown links have been normalized to repository-relative paths to prevent path leaks; all audit text, verdicts, counts, and SHA-256 fingerprints below are verbatim. Following Astra's recommendation below, the remaining P1-2 formal normalization (`trace-(m+n)` PSD spectrahedron + `I_phi > 0`), upper-shift (`S_{ij} = 1_{i+1=j}`) witness description, two minor P2 notes (`<= 4.45e-16` and two stale comments), and manifest verdict note were applied directly and `main.pdf` rebuilt cleanly before commit.

---

The experimental findings hold up. The revised paper now distinguishes successful edits from genuine changes of answer, reports where competing methods perform better, and correctly describes the strength of the statistical evidence. The remaining obstacle is the mathematical presentation. The manuscript still describes a different normalization and a different shift operator from those used in the cited proof. Both are straightforward corrections that require no new experiments.

## Technical Details & Receipts

**Round 2 disposition — NO-GO for committing and pushing the reviewed version to `origin/research/living-zeronn`, pending one remaining P1 correction.**

| Severity | Remaining |
|---|---:|
| P0 | 0 |
| P1 | 1 |
| P2 | 2 minor notes |

### Remaining P1 — Formal theorem fidelity

**P1-2 remains partially open.** The revised manuscript restores most requested premises, but comparison against Foundation commit `ed27b49b32482ef6e32e59a56f8c2878c891894c` identifies two substantive discrepancies.

1. **Gram normalization.** `MANUSCRIPT.md:57` and `main.tex:55` specify a trace-one Gram matrix. The cited Lean theorem (`Foundation/Rung0_Substrate/HankelRealizationEntanglement.lean:1568`) establishes the fixed point and unique energy minimum on the **trace-$(m+n)$** PSD spectrahedron. The theorem-matching expression is

   $$
   G_{\mathrm{Nys}}
   =\frac{m+n}{2\sum_k\sigma_k}WW^\top
   =(m+n)\frac{2J(H)_+}{\operatorname{Tr}(2J(H)_+)}.
   $$

   Restore this normalization and the corresponding trace constraint. The logarithmic capital identity also requires $I_\phi>0$, as stated in `Foundation/Rung0_Substrate/HankelRealizationEntanglement.lean:2415`.

2. **Rigidity witness.** `MANUSCRIPT.md:72` and `main.tex:67` describe a *cyclic* shift. The formal witness (`Foundation/Rung0_Substrate/HankelRealizationEntanglement.lean:345`) is the irreversible upper shift $S_{ij}=\mathbf{1}_{i+1=j}$, without wraparound. Replace “cyclic-shift” with “upper-shift” in both manuscripts.

These are reporting defects against the existing proof. The proof itself remains intact.

### Round 1 disposition

| Finding | Disposition | Verification |
|---|---|---|
| P1-1 | **Closed** | Bessel-ratio `Spine.clr`, conditional generic equivariance and experimental `tanh` dynamics are correctly distinguished. |
| P1-2 | **Partial — blocking** | Positive rank, reconstruction premises, MPS definition, collapse characterization and global-sign rigidity restored. Gram normalization and shift witness still require correction. |
| P1-3 | **Closed** | Recomputed 19/40 raw hits, 9/40 paired transitions, 9/24 conditional transitions. Exact indicator parity, respective mean lifts +4.612328 and +4.634497 nats. Figure 2 correctly labels target hits. |
| P1-4 | **Closed** | Independent recomputation gives 6/6 per model at 0.0234375 and 12/12 jointly at 0.046875. Figure 3 and published text distinguish the families. Minor stale source comments remain. |
| P1-5 | **Closed** | CLR leads all four accuracy metrics and steady margin. Buffered majority wins overall amplitude, burst margin and shifted margin. Haar donor-amplitude ties confirmed. |
| P1-6 | **Closed** | All ten receipts and publication surfaces retain `PRELIMINARY / EXPLORATORY`. Pre-lock log clearly identified as author-compiled. Archived R1 matches the original review apart from local-link normalization and reference formatting. |
| P2-1 | **Closed** | 225/240 = 93.75%, correctly displayed as 93.8%. |
| P2-2 | **Closed** | All three requested outward-rounded bounds verified against receipt values. |
| P2-3 | **Closed with minor note** | Parity-first ordering and exact versus floating-point residual distinction restored. One additional outward-rounding correction below. |
| P2-4 | **Closed** | Rank 16, full rank 191, 64 classes, 38.09545% vocabulary coverage. Independently recomputed one-sided $p=0.9999942779541016$. |
| P2-5 | **Closed** | Brazil→Portugal produces four correct answers with Portuguese unchanged. Within-injection margins and documented Rome substitutions confirmed. |
| P2-6 | **Closed** | Nine paper text files and ten receipts scanned. Joint Holm recomputation, all three replay paths, figure regeneration and PDF rebuild passed. |

### Non-blocking P2 notes

- **Residual rounding.** `MANUSCRIPT.md:86` and `main.tex:82` give an upper bound of $4.44\times10^{-16}$. The uniform receipt residual is $4.440892098500626\times10^{-16}$. Use $\le4.45\times10^{-16}$ or approximate equality.
- **Stale comments.** `generate_figures.py:310` still describes twelve independent comparisons. `reproduce.py:157` retains the old combined-family comment. Executable computations and rendered figures are correct.

### Independent verification receipts

| Check | Result |
|---|---|
| Committed receipt bytes, manifest hashes and sidecars | **10/10 PASS** |
| Epistemic tiers | **10/10 PRELIMINARY / EXPLORATORY** |
| Unit tests | **11/11 PASS** |
| ZN-H1 synthetic `-IB == -IBO` | **PASS** |
| ZN-H2 dry-run `-IB == -IBO` | **PASS** |
| ZN-H3 dry-run `-IB == -IBO` | **PASS** |
| Independent country-level Holm recomputation | **PASS** |
| Regenerated PNGs | **4/4 byte-identical** |
| Regenerated figure PDFs | **4/4 identical renders** |
| Main PDF rebuild | **8 pages, identical extracted layout text and page renders** |
| TeX diagnostics | Zero overfull boxes, one underfull box, no unresolved references |
| Workstation path scan | **Zero matches**, including PDF metadata, extracted text and binary strings |
| Original worktree preservation | **18/18 artifact fingerprints unchanged** |

The isolated replay used the supplied Python environment. Live GPU inference and the original prose corpus were not rerun. This bounded review checked the relevant pinned Lean declarations directly and relied on Round 1 for the complete kernel dependency audit.

### Updated artifact SHA-256 fingerprints

| Artifact | SHA-256 |
|---|---|
| `MANUSCRIPT.md` | `681e2cb2e23a9cfeb0ce832e2a81624a44cd027a9dcbb6d089056b0e0a4578e1` |
| `main.tex` | `51ad659257653f3b737e9dcf3b78c1ff92afe8868ad9a210a1263308efb082c5` |
| `main.pdf` | `ea23f1cd21716d7cd02f26060e05398ab601c8b22c94f42467ccab95ae8bef54` |
| `paper.json` | `41312fc44dc926a50570f6a0a4028cf29e872592c224c6677aae2396c1a12a39` |
| `README.md` | `b89c37ebdb115b7f26f7991f26b03296e2bbcb72d2ccbb835f0a8ea6292cabc7` |
| `reproduce.py` | `298618815dd057d48d6d9def35647715a6562d5ed9d6cce14f90321013885fd5` |
| `generate_figures.py` | `7bf5e8098a124c371bea9c16d8ca9e081ddf305a831027d99f90a13413b49e55` |
| R1 audit | `28a8053ef77b743ca7db8eb80dbb8051e694b25f3e59c75e92830118443115dd` |
| Pre-lock process log | `191a4737a5972854c20d7d6a4761e9e4322ef4375f5a24636f06950b0e07d5b2` |

**Recommendation:** Correct the formal normalization and witness descriptions, update the manifest’s premature all-resolved statement, and rebuild the PDF. No additional live experiments or broad adversarial review are warranted.

Strictly read-only review completed against `e1f240729fceabc597792d059e49f2e8f4ea32f0`. No repository files were modified, committed or pushed.
