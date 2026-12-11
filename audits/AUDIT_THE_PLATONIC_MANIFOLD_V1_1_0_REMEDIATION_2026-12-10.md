# Audit & Remediation Log: *The Platonic Manifold* (v1.1.0)

- **Date:** 2026-12-10
- **Scope:** Full audit consolidation covering the 40-page v1.1.0 manuscript (`papers/the_platonic_manifold/main.tex`), all Section 6 scaling/confound receipts, `papers/the_platonic_manifold/reproduce.py`, experimental scripts, and the interactive launch essay (`site/src/labs/the-platonic-manifold/`).
- **Review Passes Integrated:**
  1. Earlier adversarial cold-start audit on v1.0 (`AUDIT_THE_PLATONIC_MANIFOLD_2026-12-09.md`, 25-page draft).
  2. Multi-agent v1.1.0 expansion review (Opus 5.5, Fable 5.2, Quantitative Integrity Auditor) driving the `0%`-Wikipedia confound ablation (`exp_nonwiki_confound_audit.py`), Lean 4 Module 22 honesty fencing, and Opus launch-essay rewrite.
  3. **Fable Cross-Check Audit (2026-12-10)** on the full 40-page v1.1.0 manuscript, receipts, `reproduce.py`, scripts, and git history.

---

## Summary of Fable Cross-Check Findings & Exact Remediations

| # | Finding Raised by Fable (2026-12-10) | Resolution Applied | Verification Receipt |
|---|---|---|---|
| 1 | **Numeric slip 1 (Table 5):** `300M, D=768` blindfolded 5-LLM Top-1 printed `25.4`; receipt has `25.10`. | Fixed in `main.tex` Table 5 (`25.4 -> 25.1`) and locked via exact numeric assertion in `reproduce.py` `[5/5]`. | `reproduce.py` PASS (`Tab5 300M D768 5-LLM Blind T1 (25.10)`) |
| 2 | **Numeric slip 2 (Ledger Row 11):** Falsification Ledger printed `\alpha_E \approx 0.58`; text and receipt have `0.60` (`0.5983`). | Fixed in `main.tex` Table `tab:falsification` Row 11 (`0.58 -> 0.60`, `0.5983`, `R^2=0.981`) and locked in `reproduce.py` `[5/5]`. | `reproduce.py` PASS (`energy_exponent_alpha = 0.5983`) |
| 3 | **Omitted negative/boundary controls:** Held-out-domain (`LORFO`: `6.16% vs 1.23%`, `D3_cities 0.0%`), held-out-type (`LOTO`: `3.20% vs 1.69%`), and stricter Dark Memory shuffled control (`+8.02 pp` vs `21.60%`, `p = 2.23e-4`) were in `FINDINGS_E6_v4.md` but missing from `main.tex` & Ledger. | Added verbatim to Abstract, Section 5.1, Falsification Ledger Rows 12–13, `site/src/labs/the-platonic-manifold/index.html` Boundary 1, and `site/content/papers/the-platonic-manifold.json`. | Verified verbatim against `results/FINDINGS_E6_v4.md` L90–106 |
| 4 | **Overstated `"scaling laws"` / `"power law"` framing:** Empirical corpus curves are front-loaded and concave (`~2 pp`/decade, `67%–89%` by `20M`; `GPT-2` T1 log-log error slope bends `-0.5 -> -0.1`), dimension `D` is the dominant lever (`20.7% -> 45.8%`), and LLM-to-LLM alignment (`94.8%` comb) remains higher than count-only maps (`58.5–60.1%` comb). | Renamed Section 6 & Figure 8 caption to *Resolution Scaling Without Neural Networks*; dropped overstated `"scaling law"` / `"establish"` claims across Abstract, Intro, Section 6, Ledger Row 14, and launch site; documented exact piecewise log-log slopes (`-0.460, -0.571, -0.356, -0.166, -0.112`) and LLM-to-LLM parity gap transparently. | Checked across `main.tex`, `index.html`, and `the-platonic-manifold.json` |
| 5 | **Table 5 missing paired intervals & multi-seed variance (`388`-entity noise):** `results_zero_nn_scaling_laws_300m.json` stored only aggregates; blindfolded 5-LLM column is non-monotone against `SE ≈ 2.3 pp`. | Built and ran `experiments/exp_table5_paired_ci_audit.py` producing `results/results_table5_paired_ci_audit.json` (`sha256:ff6db8c50bdf`) with per-item ranks, entity-clustered bootstrap SE (`1.40–1.98 pp`), paired 95% CIs (`B=5,000`), 5-seed SVD (`0.25–0.53 pp`) and split (`0.44–0.90 pp`) stds, plus `1B` multi-domain paired contrast (`+1.86 pp` blindfolded T1, CI `[+0.41, +3.35]`). Added to Table 5 & Section 6.2. | `results_table5_paired_ci_audit.json` (`sha256:ff6db8c50bdf`) + `reproduce.py` PASS |
| 6 | **Candidate retrieval pool sizes ambiguous:** Needed explicit statement that retrieval ranks among held-out items only (`2,000` words, `600` sentences, `388` entities). | Explicitly stated in Abstract, Section 6.2, and captions of Tables 2, 3, 5, and 6 (and launch essay). | Verified in `main.tex` |
| 7 | **`reproduce.py` checked hashes & toy identities only:** Did not assert manuscript table numbers against JSON receipts. | Upgraded `papers/the_platonic_manifold/reproduce.py` to 5 stages: 14 SHA-256 locks + `[5/5]` asserting **33 headline manuscript table & ledger values** directly against frozen receipts (`0.03 s`, caught `D=768` `99.55%` vs `D=1024` `99.45%` distinction immediately). | `reproduce.py` ALL 5 STAGES PASS (`0.03s`) |
| 8 | **Hardcoded local home paths in newer scripts:** Present in Section 6 & companion scripts. | Replaced with `os.environ.get` / `REPO_ROOT` / `Path.home()` across `exp_zero_nn_scaling_laws.py`, `exp_nonwiki_confound_audit.py`, `exp_mode_l2_clifford_clr_denoising.py`, `eval_atlas_v2_benchmark.py`, and `run_step4_colab_gpu.sh` (plus `0` in new scripts). | `grep -rnI "/Users/" experiments/ papers/ zero_nn/` -> `0` matches |
| 9 | **Missing Section 6 findings note, audit log, and git commits since Dec 7:** Nothing from Section 6 was committed or written up outside `main.tex`. | Created `audits/FINDINGS_SCALING_AND_CONFOUND_AUDIT_2026-12-10.md` and this remediation log; committed all Dec 8–10 paper, script, result, audit, atlas manifest, and doc artifacts locally (keeping all repos strictly `PRIVATE`, no remote push). | `git status` clean locally |
| 10 | **Missing neural model-size ladder on same axes (Section 8.1 / Fable #5):** All five evaluated LLMs are 7B–9B. | **COMPLETED ON NVIDIA L4:** Ran 10-model fixed-rank (`d_proj=192`, `ell=floor(0.25 L)`) ladder (`Pythia 70M->6.9B` + `Qwen2.5 0.5B->7B` + live causal steering) producing `results/results_model_size_ladder_gpu.json` (`sha256:9c5bb8b48b27`), Figure 9 (`fig9_model_size_ladder.png`), Section 6.5, Table 8, Ledger Row 15, and `reproduce.py` numeric locks. Reported both strong monotonic `Pythia` (`+26.8 pp` `0%`-Wiki, `ρ=1.00`) & blindfolded `Qwen2.5` steering (`+9.12 pp`) gains AND transparent caveats (`Qwen2.5` static plateau, `1.5B->7B` unredacted dip, `S2K` mean-pool reversal). | `results_model_size_ladder_gpu.json` (`sha256:9c5bb8b48b27`) + `reproduce.py` PASS (`15` hashes, `43` assertions) |

---

## Final Verification Checklist (v1.1.0 Post-Remediation)

- [x] `pdflatex + bibtex + pdflatex + pdflatex` compiles `papers/the_platonic_manifold/main.pdf` cleanly with zero unresolved references/warnings.
- [x] `site/public/papers/the-platonic-manifold.pdf` SHA-256 matches `papers/the_platonic_manifold/main.pdf` byte-for-byte.
- [x] `PYTHONPATH=../.. python3 reproduce.py` passes all 5 stages (`15` SHA-256 locks + `43` table/ledger assertions).
- [x] `grep -rnI "/Users/"` across `experiments/`, `papers/`, and `zero_nn/` returns `0` hits.
- [x] `site/` `npm run build && npm test` passes (`79/79` checks, `0` framing violations, `0` prose jargon hits).
- [x] Local git commits clean; all GitHub repositories remain strictly `PRIVATE` (no `git push`).
