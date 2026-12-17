The design tests whether ordinary attraction selects the entire wave family. The main caution is mathematical. A field of unit quaternions lying exactly in that family must occupy just one branch. The experiment can still test approximate mixing. Report each branch separately even when the stronger test fails.

## Technical Details & Receipts

**HYPOTHESIS · R-V1 pre-run R1.** No blocker found in the proposed numerical test. The dynamics, capital derivative, hidden target, graph controls, paired starts, scoring and fixed split agree with the protocol. Read-only inspection, no experiment run.

**ALGEBRAIC IDENTITY.** Write \(Q=UB+VC\) in the radius-two coordinate frames \(U=X+\varphi Y\), \(V=X+(1-\varphi)Y\). Set \(M=BB^\top,N=CC^\top,L=BC^\top\). Independent sign changes on the mixed vertices force all off-diagonal entries to vanish. Axis and permutation constraints then give \(M=mI,N=nI,m+n=1/4,L=0\). If \(m>0\), \(B\) is invertible, forcing \(C=0\). The exact obstruction does not establish impossibility at the preset approximate tolerances.

**Secondary diagnostic.** Consensus or a pure branch can leave the training matrix rank-deficient. Completing the fitted basis with arbitrary singular vectors would obscure this. The author reports adding a rank guard and fixture, pending owner verification. Raw selection criteria are unaffected.
