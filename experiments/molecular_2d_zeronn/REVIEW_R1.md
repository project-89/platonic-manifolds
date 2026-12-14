**Story Emerging from the Data — PRELIMINARY / EXPLORATORY.** The direct path uses 2D chemical features and corpus-derived token geometry. The fixed GPT-2 vocabulary supplies token IDs only. No LLM inference, weights, or activations enter the study.

**R1 PASS, 0 P0 / 0 P1.** The structural splits, training-only fits, full-space cosine normalization, tie handling, class averaging and conditional CKA calculation agree with the protocol. Two nonblocking P2 notes before locking. Token-codebook seeds 20261215–19 overlap five molecular bath initialization seeds. Use a disjoint seed range to remove that dependence. `views.py` also pools archived float16 Capital rows without restoring unit norms after rounding. Apply `unit` to match the stated normalization. Static review only, without reading the large atlas or scoring outcomes.

## Author response

Both changes precede scoring. The token seeds now run from 20262215 to 20262219 and noise-input seeds from 20262715 to 20262719. Normalize the archived Capital rows after conversion to float64.
