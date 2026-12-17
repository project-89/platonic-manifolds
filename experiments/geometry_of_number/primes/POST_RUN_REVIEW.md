# Independent check of anonymous factor recovery

We asked whether tapping the network could reveal the basic pieces of an anonymous multiplication table and how often each appeared. Recovery passed, but changing the connections gave no advantage. Every masked table still had enough clues for direct calculation, and fixed connections worked just as well. The next test should vary which clues survive near the point where recovery breaks down.

## Technical Details & Receipts

**R-P1 independent post-run verdict — PASS for recovery. HONEST NULL for living advantage. No reachable P0 or P1 findings.**

- Verified the 12 source hashes at `453bc57c8c75fc0b741a8a5fc1e4a52954633dab` and all 75 manifest entries at `d671a89475ef5f06c4915a51eaff77ea0d4777d9`. Bundle SHA-256 `96ee94df15d9b336662296571d0d3d867f13e0d6f2a95df069b3462f186dd5de`. Manifest SHA-256 `0e23a905122a4d85157e1b984ecb0297a20af165c9260a6b724031a21c4101aa`.
- Rebuilt keys, masks, unordered-pair splits and noise draws. Independently reconstructed signed slopes, checked recorded physical gates against matrix exponentials, calculated exact rational ranks, and used pivoted QR, GESVD and bounded least squares to reconstruct all 876 readings. All predictions, failures, row scores under one common column permutation, summaries and gates matched. No production scorer or new physical run.
- Live, fixed, strong, matched and direct each recovered 24/24 complete and 24/24 masked tables, including all 448 rows per condition. Each scored 0/24 sparse. Exact nullity equaled the hidden dimension throughout complete and masked panels and exceeded it throughout sparse panels. The absence shortcut scored 0/24 masked sets with 40 disguised composites. Unfiltered masked recovery fell to 21/24. Seeds `1612015`, `1612211`, `1612212` each added a disguised composite. Tenfold noise gave 0/24 masked tables.
- **P2 numerical caveat.** In 8 sparse direct fits, SciPy NNLS reported a distance inconsistent with its returned coefficients. Both distances exceeded the decision threshold, and independent bounded least squares confirmed all saved classifications. Changing the basis and group order exposed sensitivity on sparse seed `1612023`. No locked decision changed. The audit covers recorded checkpoints and predictions. Physical replay is separate.

---

**PRELIMINARY / EXPLORATORY · Author note.** The text above is the independent native reviewer's final report verbatim. The [independent rescorer](independent.py) is preserved at SHA-256 `8ccda75616146c3684c659ca5136e512aa0814abf74189fb38a60d2d2d1e26c6`. I repeated its checks and separately reproduced the reported residual issue on the locked basis. See the [replay instructions](REPLAY.md).
