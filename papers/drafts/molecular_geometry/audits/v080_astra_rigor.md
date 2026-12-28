# Astra Rigor & Replay Audit — Preprint v0.8.0 (`gpt-6.3-astra`)

- **Auditor:** Astra (`gpt-6.3-astra`, `reasoningEffort: "high"`, cold-start read-only audit)
- **Thread:** `[Astra Rigor \& Replay Audit: Preprint v0.8.0](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Adfbada1e-8e66-4fda-8afc-1771cc62927c%3Adelegate-task%3Apaper-mwn-v080-rigor-astra)`
- **Verdict:** `0 P0`, `4 P1`, `5 P2` — all measurements reproduced (`36/36` manifest hashes PASS, `9/9` L20 scaling PASS, `9/9` L21 scaling PASS, `10/10` L22 PASS, L20/L21 4-model summaries byte-identical, L22 Part 1 byte-identical, L22 Part 2 `20/20` arms & `14/14` contrasts exact, `reproduce.py` exit 0). All P1 and P2 reporting findings resolved before commit.

## Point-by-Point Disposition

| Severity | Finding | Resolution in v0.8.0 |
|---|---|---|
| `P1-1` | Holm-adjusted `Desc15D` two-sided p-values are all `0.00079984` (`<= 0.0008`, not `<= 0.0006`) | Fixed to `p_Holm = 0.0008` in `main.tex`, `paper.json`, `results/molecular_2d_rigid_rotation/RESULTS.md`, and `AUDIT_ASTRA.md`. |
| `P1-2` | Block 0 `G_CLR` failure description contradicted receipts (`summary_4models.json:10`) | Corrected in `main.tex` Sec. 5.5 and `paper.json`: passing checks were uniform (`0.00277` vs `0.01456`) and reg-only (`0.00277` vs `0.00399`); failing checks were convergence certification, true-channel discovery (`env_chem -> K_layout`), switching recovery into `env_layout`, and shadow MSE (`0.00277` vs `0.00266`); removed nonexistent return-to-env-1 claim. |
| `P1-3` | Part 1 semantic transfer uses supervised calibration probe on top of unlabeled rotation | Disclosed explicitly in Sec. 8.1 and Appendix C (`Table tab:l22-supp`); separated joint chance (`6.25%`) from per-axis chance (`50%`). |
| `P1-4` | Runner provenance (`OLMo-13B` amended L21 `80774ee7`, `runner_matches_lock_sha=false`; `Qwen-14B` `--allow-dirty`) and blanket preregistration overstated | Narrowed Sec. 1 framing to staged studies (pre-registered 7B benchmarks, 13B/14B scaling extensions on locked bundles, exploratory orthogonal-rotation analyses) and documented exact per-model runner SHAs in Appendix C. |
| `P2-1..5` | No "matches ridge" equivalence; one-sided Llama Holm `0.0384`; restore `A3_raw_lp` fail, unified-live deficits (`-6.83/-5.50 pp`), Qwen open `16/10/3`, both models repeating pyridine/polar opening in direct surgical prose; OLMo settled `0.2993`; Qwen `comp_3` (`49.5%`) vs OLMo `comp_4` (`0.0%`); fix `reproduce.py` L20 norm key & strict tracked NPZ checks + accurate replay/Lean-receipt scope; remove stale 14B pending text and fix `../../../results/` paths | All 5 P2 groups resolved cleanly across `main.tex`, `reproduce.py`, `evidence.json`, `paper.json`, and `README.md`. |
