# M3D-02 · Independent source review

Verbatim R1 before measurement, after the protocol commit and before the code lock.

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY**

M3D-02 isolates whether molecular shape improves retrieval when the live 2D trajectory stays fixed. The graph control changes distances in both density and charge features while preserving atom order, charges and bond exclusions. The placebo breaks reference correspondence while keeping each query intact. Even a gain would concern this readout on a previously examined cohort. It would leave the causal contribution of adaptive dynamics unresolved.

**R1 pre-run review against `f7517bb` · No P0/P1 findings.** I compared `geometry_features.py`, `geometry_transfer.py` and `geometry_summary.py` with the legacy implementations. Residualization, PCA and rotations fit references only. Candidate normalization retains the full native radius, including after spelling subtraction. Archived retrieval and class decisions serve only as parity checks. Fractional hits are averaged across draws before jointly resampling intact structure groups. The bootstrap renormalizes sampled mass and preserves fixed inverse-class weights for recall. All three primary lower endpoints must exceed zero. The separate driver must also veto a gain if graph powers clip.

This was a source review. I did not execute the experiment, inspect new scores or review the driver.
