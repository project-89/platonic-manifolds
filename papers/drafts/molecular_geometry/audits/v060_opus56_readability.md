# Flagship Preprint Audit — Opus 5.6 (Readability, Structure & Mainstream Formatting)

- **Auditor:** Opus 5.6 (`claudeAgent` / `claude-opus-5-6`, `effort: xhigh`)
- **Manuscript Audited:** *A Molecule Without Its Name* (`v0.6.0` R1 draft, 23 pages)
- **Disposition:** `MIXED / FIX BEFORE COMMIT`

## Plain-English Verdict

The opening question and the four skeptic's questions in the introduction are excellent, as are the class/spelling figure and dial-swap grids. However, the draft reads too much like a lab logbook set in a preprint template: the abstract is overlong (`461` words / `~3,300` chars vs arXiv's `1,920`-character cap), the middle sections pack `28–30` numbers per `100` words without showing the reader a concrete worked example, four headline claims outrun the paper's own data, and the copy-paste command in the PDF breaks due to LaTeX converting `--` into an en-dash.

## Key P0 Findings

- **P0-1 (Reproducibility invitation):** Wrap `--no-project --python` in `verbatim` so dashes do not become en-dashes; explicitly distinguish git-tracked summaries/transcripts/Lean replay from the ~230 MB local raw `.npz` score archives.
- **P0-2 (Abstract):** Cut from `461` words (`~3,300` chars) to under `1,920` characters (arXiv limit), opening boldly without internal vocabulary or percentage clutter.
- **P0-3 (Four data-matching fixes):**
  - (a) `68°–76°` plane rotation occurs at `K=10` (`40°–51°` at `K=1`); OLMo-2 still holds `78.98%` at `K=1` fixed, and refitting alone at `K=1` does not rescue accuracy (`51.4%`/`56.3%`), so rotation accompanies the loss rather than explaining all of it.
  - (b) Random directions in `3584D–4096D` spaces already average `~89°`, so `83°–88°` alone is not striking without a random baseline — lead with the dial swaps.
  - (c) Disclose the template-level polarity reversal in each model (`Qwen` `comp_1`: `0.0% → 100.0%`; `OLMo-2` `comp_3`: `15.3% → 84.3%`).
  - (d) Distinguish option-naming direct generation (`0` conflicts) from open-ended prompts (`37` conflicts, `0%` 3-of-3 in OLMo-2).
- **P0-4 (Untangle "Layer"):** Reserve Layers 1–4 for the epistemic peeling ladder, use "traits" for `C/P/L`, and "blocks" for transformer depth; change subtitle to *Wordless Bond Graphs Causally Steer Frozen Language Models*.
- **P0-5 (Concrete worked example):** Show one real test sentence beside two isomer structures and one wrong alternative *before* any results, defining individual/paired accuracy, swap, steering oracle, Tier 1, and Tier 2.
- **P0-6 (Narrative Section 4):** Head each subsection with a clear scientific question and move gate codes and secondary numbers to an appendix table.

## Key P1 & P2 Findings

- Move Results earlier (1-page method overview up front; place Lean theorems beside the phenomena they explain; move dense kernels and Table 1 to Appendix).
- Give Layer 3 its own short subsection; add Related Work (citing Text2Mol, MolCA, CKA, activation patching, activation steering, and all five Layer 1 models) and Limitations.
- Correct study count to twelve (`E7c`, `I5`, `L11–L20`), retitle "Instruction-Tuned Chat Leap" (OLMo-2 fell `67.6% → 64.3%`), fix `"46.89% ass"` → `"46.89% paired"`, fix Table 7 landing inside the bibliography (`\FloatBarrier` + wrapping columns), remove colored callout boxes / typewriter stamps in headings, rebuild Figure 1 around the worked example, plot actual plane angles in Figure 3A, include failed FG2 in Figure 5B, fix Figure 7 label spacing & legend colors, update `README.md` and `paper.json`, use "moving one group" instead of "moving one atom".
