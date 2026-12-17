# Rechecking the follow-up question

Every possible pair of questions has its own record. The reader can use the reply it actually received and cannot see what a different question would have revealed. To check the results, reconstruct the choices from the visible facts and compare each decision with the entire hidden table.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-P5.** Run at the leaf root with clean local history and the versions in [lock.json](../../../../results/geometry_of_number/primes/second/run/lock.json).

```sh
set -eu
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
m=experiments.geometry_of_number.primes.second
q=results/geometry_of_number/primes/second
lock=0c166dc57b80831de0155eff80f460812eb30586
python3 -B -m unittest "$m.test_second"
python3 -B -O -m unittest "$m.test_second"
(cd "$q" && shasum -a 256 -c SHA256SUMS)
(cd "$q/run" && shasum -a 256 -c receipts.sha256)
python3 -B -m "$m.run" check "$lock"
python3 -B -O -m "$m.run" replay "$lock"
python3 -B -O -m "$m.independent"
```

The original invocation was `python3 -B -m "$m.run" run "$lock"` from the clean lock with an unused output directory. On a results checkout use replay. It checks every locked deterministic file in memory. Comparison graphics and timings are outside the replay manifest. Peak native RSS on Darwin is in bytes.

### How to read a receipt

Every [gzip JSON file](../../../../results/geometry_of_number/primes/second/run/) holds one view. The 11-row practice tree 517999 is excluded. The label permutation maps source slots to fresh slots. Only the visible products go into planning. Prior R-P4 views are regenerated for fingerprint comparisons only.

- The search pool records candidate keys constructed from visible decompositions, with units, family and square predictions. Each row is an anonymous slot's count vector. Inventory indices refer to this pool and are local to the view.
- Each node records a first site x, reply, surviving model indices and scores per possible follow-up y. After y the three scores give the mass resolved for complete inventory, generator set and family. Binary has weight 12 and each packed model weight 1. These are contributions out of 24. They include every possible second reply within this first branch.
- Fixed rows give x, y and the three scores with y held constant across first replies. Adaptive rows give x and the three scores independently maximized within each possible reply. The stored policy lists encode uniform choices over entries. Unqualified fixed and adaptive optimize full inventories. Suffixes mark separate objectives. Count only reachable branches when counting deterministic trees.
- Each world contains a truth key and 210 mutually exclusive transcripts. Fields x and a are the first site and reply, y and b the second. A reply is either an anonymous slot, including 0, or ABSENT from the complete finite table. Kept indices are the models agreeing with the transcript. A null decision is an abstention at that endpoint.
- In the [report](../../../../results/geometry_of_number/primes/second/run/report.json), correct, wrong and abstained rates are exact rational strings, with extrema over fixed view-key cases after averaging over policy choices. Balanced scores are means of the two families' correct rates. The minimum packed gain compares the primary lotteries on the same view and hidden key.

### Optional exact-count cross-check

**PRELIMINARY / EXPLORATORY.** This post-run check compares the archived action values in every view against the fixed-pair and first-site counts in the [argument](README.md). The binary labels are used after decisions only.

```sh
python3 -B - <<'PY'
import gzip,json
from pathlib import Path
from collections import Counter
r=Path('results/geometry_of_number/primes/second/run')
for seed in range(518000,518018):
 p=json.loads(gzip.decompress((r/f"{seed}.json.gz").read_bytes()))
 s=p["search"]
 sizes=[sum(row) for row in p["binary"]]
 f=Counter()
 for x,y,t,_,_ in s['fixed']:
  if x>=y:continue
  a,b=sorted([x,y],key=lambda i:sizes[i])
  if sizes[b]==1:kind='singletons'
  elif sizes[a]==1 and sizes[b]==2 and any(i and j for i,j in zip(p["binary"][a],p["binary"][b])):kind='incident'
  else:kind='other'
  f[kind,t]+=1
 if f!={('singletons',6):6,('incident',4):12,('other',0):87}:raise ValueError(f)
 for x,t,*_ in s['adaptive']:
  if t!={1:8,2:4,3:0,4:0}[sizes[x]]:raise ValueError(x)
print("All views match the fixed-pair and adaptive first-site census")
PY
```
