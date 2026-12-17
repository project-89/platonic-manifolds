# Independent post-run audit

The primary audit reproduced a mixed result. The reader used the order of past steps to find omissions sooner, but corrected counts did slightly better. The guide’s preference was already clear from the path, so revealing it added almost nothing. The weaker panel can test whether that changes when the guide is harder to identify.

## Technical Details & Receipts

- **PRELIMINARY / EXPLORATORY** — All 1,080 primary histories passed independent checks. Search, direction and order passed. Added value over counts failed.
- Mean conditional questions were 7.208613 live, 7.210394 for counts and 7.204423 for log-corrected counts. The mean value of source knowledge was 5.79528 × 10⁻¹⁰ questions.
- `experiments/geometry_of_number/hidden_source_audit/check.py` passed on primary only. The script independently checks likelihoods, preserves recorded benchmark tie order, and reintegrates the first history of each bank. Weak data remained unopened. No commits.
- Script SHA-256 `98dd71cf829464415f4b8cc231dedf019b14fc28f79aa049d4ed4398017a2795`

### Extension check by the study coordinator

**PRELIMINARY / EXPLORATORY.** After opening the separately locked weak panel, the coordinator ran the unchanged [independent checker](../hidden_source_audit/check.py) on both archives. All checks passed. The same script found that weak direction recognition and added value failed, while search and the order comparison passed. This is reuse of the independently written check, not a separate human review. The subsequent analysis within neutral labels is exploratory and outside that check.

```text
PASS independent audit 9a448ebdf7323d69430ba19ed408c10464b4b234 720 histories {'added': False, 'direction': False, 'order': True, 'search': True}
Live recall [0.07916667 0.16666667 0.99583333] mean value of source 0.009827069480542037
live conditional (all, near, far) [7.89497383 7.83305756 7.85186393] sampled 7.776388888888889
fine conditional (all, near, far) [7.89497383 7.83305756 7.85186393] sampled 7.776388888888889
```
