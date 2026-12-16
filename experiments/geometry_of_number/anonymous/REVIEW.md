# Independent review of the hidden table

The arithmetic question is whether a partial set of facts forces an answer once we choose a rule for combining coordinates. The reviewer found the planned comparison suitable for that question. A successful prediction would leave open how to discover the rule.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Pre-run review, verbatim.

> The hidden-table test asks a clean question. If multiplication adds coordinates, do the revealed facts force a unique missing answer? The code withholds those answers, counts ambiguity as a miss and breaks the relationships while preserving symbol frequencies. A pass would show conditional recovery. It would leave open whether a physical system discovers the rule or a preferred distance.
>
> Technical Details & Receipts · PRELIMINARY / EXPLORATORY · R1 static review of anonymous/PROTOCOL.md, study.py and test_study.py. No blocking defect found. I independently counted (10⁴ − 2×256 + 1 + 15)/2 = 4,752 unordered nonidentity facts. Nested prefixes exclude all 512 test inputs and reversed duplicates. The SVD retains the complete right nullspace at both shapes, zero-dimensional collapse ties all candidates, and the control changes every output while preserving its multiset. The declared primary decision matches the scorer. The eight masks share one table. No benchmark, test execution, data inspection or edits.

**PRELIMINARY / EXPLORATORY** · Independent post-run review, verbatim.

> The hidden multiplication table does force the missing answers when enough facts are supplied. At an intermediate point every miss involved a symbol absent from the available facts. Shuffling the answers erased recovery even though all the names appeared just as often. The next question is whether a physical system discovers a useful rule without being supplied product additivity.
>
> ## Technical Details & Receipts
>
> PRELIMINARY / EXPLORATORY · PASS. Using exact integer elimination on a rational basis, no floating tolerances or production imports, I independently reproduced all 96 nullities, 49,152 candidate counts and decisions, all per-mask and pooled summaries, and the primary verdict at cd24442. Observed correct per 4,096 queries by ascending budget were 7, 3,056, 4,021, 4,096, 4,096 and 4,096. At 512 facts, 4,021/4,021 queries with all three IDs seen were forced, leaving 75 involving unseen IDs. At 1,024 facts and above all 8 masks have nullity 4 versus 0 shuffled, where all 255 candidates tie. Recreated all seeded ID tables, unordered splits and shuffled outputs exactly, verified role counts, report hashes and source lock, and found no leakage. Masks reuse one finite table. Audit read-only via stdin. Report SHA-256 211d97dfc6adeb06e5274f28ae999169727491a09ca60435ebad96011e361f02.

The reviewer preserved the independent exact decisions and rank check in [exact.py](exact.py). The seeded generation and aggregate checks were separate.
