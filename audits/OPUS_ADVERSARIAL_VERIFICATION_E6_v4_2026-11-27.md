**Verdict: CONDITIONAL PASS.** I found no P0 in the material you pasted. Seven wording and scope edits are required, and five disk checks I couldn't run are conditions of the verdict.

Every local tool call this session returned empty output. That includes Bash, Read, Glob, Grep and the Explore agent. So I audited only against the pasted JSON and markdown, and could not check hashes, file timestamps or code.

**What holds up:**
- **E1 passes as pre-registered.** γ* = g20 was chosen on val (30.25%). Rule 2, the class-level wording, was correctly triggered.
- **Almost every scoreboard number matches the JSON exactly.** That covers E1 per recipient, all of E2, E3, E4 and E5, all nine Holm-adjusted values, and the U-vs-random p of 2.98e-8 (26 hits against 0).

**Mismatches and drift (P1):**
1. **The headline drifts from the locked Rule 2 sentence.**
   - It adds a WD-only clause that has no Holm correction. Its p = 0.0004 is just the bootstrap floor, and its net lift (+10.55) is *below* the name control's (+11.51).
   - It is titled "Opus-Certified"; a reviewer is not a certifier.
   - "Zero neural networks" needs scoping: each map is a Procrustes fit to the recipient's own hidden states.
2. **E4's "11.4× selectivity for latent memory" isn't supported.**
   - The random vector already flips 17.4% of DM items but 0% of U items. Net of that, the gap is 4.7×, not 11.4×.
   - On both sets the arms rank identically (unredacted > PRIMARY > name > shuffle > random), with U at 7.1 > 2.6 > 1.3 > 0.7 > 0.0. That is the signature of external label transfer.
   - The DM criterion is OR, where my checklist specified AND. Under OR nearly every raw miss "verifies".
3. **LOTO is not "exactly as pre-registered".** It is +1.51 pp over null with Holm p = 0.026: small, but not null.
4. **The leakage ladder doesn't reproduce.**
   - r = 0.9926 does not come out of the reported values: I get 0.995 or 0.996 for the 4-point ladder.
   - "Monotonically" is false, because the name arm's leak meter is above WD's while its causal accuracy is below.
   - The L1 and L2 levels were never run live.
5. **The SameObjTop1 range is cherry-picked.** The fail-closed arms span 43.7–55.5%, not 49–55.5%. The figures come from the legacy split at γ=10, and the name control alone reaches 35%.
6. **The +5.57 pp "specificity" CI is not in the JSON.** It is a post-hoc contrast outside the Holm family. It shows object-level discrimination, not entity-level.
7. **Scope and leak disclosure are missing.**
   - The 438 pairs come from only 3 domains, with no professions.
   - 8.96% of fresh items still contain the literal target word.
   - The external gazetteer from Step 0 #4 is independent of the split. The prereg's reason for leaving it out misreads that item.
   - Name, WD and unredacted arms ran at γ=10, not the selected γ=20.

**It escalates to BLOCK if either of these disk checks fails:**
- The SHA-256 of the evaluation harness doesn't match the pre-registration.
- New entities are coupled to each other during settling, rather than only to the frozen train set.

The plan file has the exact replacement text, the P2 list, and an offline re-analysis that needs no GPU. That re-analysis covers a leak-free sensitivity check, γ-matched contrasts, an object-in-train split, and DM under the AND criterion.


<invoke name="ExitPlanMode">
</invoke>
