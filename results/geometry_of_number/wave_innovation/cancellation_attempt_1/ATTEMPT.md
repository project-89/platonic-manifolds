# Start stopped before any probe was run

The file list was in a different order from the one expected by the checker. Every individual file matched. The start stopped before it read the probe states or simulated any forecast. We kept the empty attempt location with this note, sorted the list, and kept all methods unchanged.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · launch record.** At commit `8e100ebd`, `carry.py run` created an empty directory and raised `ValueError("Diagnostic source changed")` before the first manifest. The sidecar passed `shasum -a 256 -c` but the in-process comparison builds the list in lexicographic filename order. The follow-up commit sorts the existing lines by filename. The earlier sidecar remains in Git. No data, solver, score or analytic condition changed. The main study archive is independent of this restart.
