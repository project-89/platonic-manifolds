# Replaying I5I

## Archived measurements

**PRELIMINARY / EXPLORATORY** · Use a clean Platonic Manifolds checkout and the [I5G environment](../molecular_2d_hydration/REPLAY.md) including Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1 and RDKit 2025.09.1. The archived input and score checks are offline and CPU-only. Use a new external directory for each run. These commands assume the leaf repository root.

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=experiments.molecular_2d_hydration_families
r=results/molecular_2d_hydration_families
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_families"
python -B -m "$m.report"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
for f in "$r"/scores/*.npz; do
    cmp "$f" "$work/scores/$(basename "$f")"
done
python -B -m "$m.report" "$work/scores" --write
python - "$r" "$work" <<'PY'
import json, pathlib, sys
a,b = [json.loads((pathlib.Path(d)/"scores/report.json").read_bytes()) for d in sys.argv[1:]]
for x in (a,b):
    x.pop("seal")
assert a==b
PY
```

**PRELIMINARY / EXPLORATORY** · New commits change the commit field in pre-run receipts and hence their seals. The two builds at the scoring lock matched on every file. A later replay should compare the numerical archives and report values. Other numerical libraries may introduce floating-point differences.

**PROVEN (Lean 4)** · [Replay four identities](lean/README.md) with the pinned Foundation dependencies.

## Data and attribution

**PRELIMINARY / EXPLORATORY** · The labels are derived from the following sources. We selected eligible records, converted units, assigned bands and paired structures. Retain the original attributions and terms with the data.

- R. Sander (2023), [Compilation of Henry's law constants (version 5.0.0) for water as solvent](https://doi.org/10.5194/acp-23-10901-2023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source lines and citation keys refer to the SQL release. We read it as text and applied the [errata](https://www.henrys-law.org/henry/errata.html) exclusions from I5H. L and R help resolve identities only.
- R.-U. Ebert, R. Kühne and G. Schüürmann (2023), [Henry’s law constant and log Kaw](https://doi.org/10.1021/acs.est.2c05623), [supporting information, Table S4](https://ndownloader.figstatic.com/files/38565181), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep these source terms separate from the code license. The repository contains the selected derived records with original indices. Use Poppler pdftotext 26.02.0. The parser recognizes 2,576 rows of 2,636 with its CAS and category pattern. The [source code](sources.py) accounts for two index labels displaced on S51. We used curated values in both the authors’ training and prediction splits. Their model predictions never enter the labels.
- [PubChem](https://pubchem.ncbi.nlm.nih.gov/) and the chemical identifier TSVs in [chemicals 1.5.2](https://pypi.org/project/chemicals/1.5.2/) resolve structures. Rebuild the PubChem request keys with the first lines of `pubchem` in [sources.py](sources.py). Query consecutive blocks of 48 in sorted order using the [I5H request URL](../molecular_2d_hydration_matched/sources.py). The [retained responses](../../results/molecular_2d_hydration_families/structures/manifest.json) preserve the exact public records used.
- [FreeSolv](https://github.com/MobleyLab/FreeSolv/tree/6c7d19b4b565537365ffd22006aa2cd4643200c6), Mobley, Guthrie and contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This earlier compilation supplies reference pairs and exclusion history. See [I5G](../molecular_2d_hydration/REPLAY.md) and [I5H](../molecular_2d_hydration_matched/REPLAY.md) for the language archives and BASE, SUBSPACE, DUAL, ASPECTS and PAIRED cache locations.

```sh
curl -fsSL https://www.henrys-law.org/henry_data/henry_5.0.0_sql.zip -o "$work/sander.zip"
curl -fsSL https://ndownloader.figstatic.com/files/38565181 -o "$work/table.pdf"
curl -fsSL https://files.pythonhosted.org/packages/22/f5/59eea489c5faf02e651744057bb93d89aacf6c3c3f404abbc4217b7ceae1/chemicals-1.5.2-py3-none-any.whl -o "$work/chem.whl"
curl -fsSL https://raw.githubusercontent.com/MobleyLab/FreeSolv/6c7d19b4b565537365ffd22006aa2cd4643200c6/database.txt -o "$work/database.txt"
python -B -m "$m.panel" "$work/panel" "$work/sander.zip" "$work/table.pdf" "$work/chem.whl" \
    "$work/database.txt" "$BASE" "$SUBSPACE/complete" "$DUAL" "$ASPECTS" "$PAIRED"
cmp "$r/panel/panel.json" "$work/panel/panel.json"
python -B -m "$m.prepare" "$BASE" "$work/inputs"
cmp "$r/features.npz" "$work/inputs/features.npz"
```

## Archive layout and custody

**PRELIMINARY / EXPLORATORY** · Consecutive rows form pairs, first UFZ direct (0–6), then Sander V (7–24) and UFZ type 2 (25–49). The setup file adds 48 reference pairs to the front of the band array only. Score axes are ordered route, fit (real then 999 or 199 reference swaps) and test pair. Assignment axes are ordered route, evaluation permutation and test pair. Setup records the exact route order, permutations, swaps, mass and logP order. The report stores panel indices, weights, all route, omission and stratum summaries and both decisions.

**PRELIMINARY / EXPLORATORY** · Panel selection ran at 6102fb2 and insertion at 04965ea. Inputs were archived at 23fca85. The protocol, reviews, scoring and decision code were locked at 93ed3a8. Scores were archived at dbe99e1. Two independent builds at each lock gave byte-identical panel files, physical inputs and score directories. The [review](REVIEW.md) also records a separate reconstruction from the original coordinates.
