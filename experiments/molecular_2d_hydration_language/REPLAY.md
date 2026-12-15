# Replaying I5K

## Offline checks

**PRELIMINARY / EXPLORATORY** · Start in a clean Platonic Manifolds checkout with the [I5J numerical environment](../molecular_2d_hydration_residual/REPLAY.md). The archived replay uses no network, model weights or GPU. Use an empty external directory. Different BLAS implementations or versions can introduce floating-point differences.

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=experiments.molecular_2d_hydration_language
r=results/molecular_2d_hydration_language
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_language"
python -B -m "$m.report"
python -B -m "$m.followup"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
python -B -m "$m.report" "$work/scores" --write
python -B -m "$m.followup" --run "$work/followup"
for stage in scores followup; do
    for f in "$r/$stage"/*.npz; do
        cmp "$f" "$work/$stage/$(basename "$f")"
    done
done
python - "$r" "$work" <<'PY'
import json, pathlib, sys
for stage in ("scores","followup"):
    a,b = [json.loads((pathlib.Path(d)/stage/"report.json").read_bytes()) for d in sys.argv[1:]]
    for v in (a,b):
        v.pop("seal")
    assert a == b
PY
```

**PRELIMINARY / EXPLORATORY** · Seals depend on the pre-run commit field and change on later commits. The two runs at each recorded lock were byte-identical including their seals. The separate post hoc analysis reads the sealed score archive. See the [independent checks](REVIEW.md).

**PROVEN (Lean 4)** · [Kernel replay](lean/README.md) requires the pinned Foundation revision and its built dependencies.

## Rebuild the language inputs

**PRELIMINARY / EXPLORATORY** · Use the original [I5J data and terms](../molecular_2d_hydration_residual/REPLAY.md#sources-and-physical-inputs), [I5I wordings](../molecular_2d_hydration_families/PROTOCOL.md) and [matrix inputs](../molecular_2d_matrix/PROTOCOL.md). BASE contains the GPT-2 tokenizer, token archive and spectral prefix of the [9.2B-token atlas](../../atlases/partial_9b2_window5/README.md). QWEN contains the pinned 7B tokenizer, configuration and weight index from [the recipient specification](../molecular_2d_gpu/models.json). Use the [recorded Metal environment](../../results/molecular_2d_hydration_language/qwen.json) for the second command. It streams 7.81 GB from the pinned public checkpoint into RAM, checks both full hashes, replays 20 earlier phrase states and checks that two new forward passes agree. Only the checkpoint tensors used by the first seven blocks enter inference. No new language model is trained.

```sh
python -B -m "$m.prepare" "$BASE" "$QWEN" "$work/language"
python -B -m "$m.stream" "$QWEN" "$work/qwen"
cmp "$r/language.npz" "$work/language/language.npz"
cmp "$r/qwen.npz" "$work/qwen/qwen.npz"
```

## Axes and commit history

**PRELIMINARY / EXPLORATORY** · The 94 test comparisons follow [I5J order](../molecular_2d_hydration_residual/REPLAY.md#files-and-indexing). Setup prepends 48 references to the band and chart arrays only. Each score archive holds 1,000 × 94 decision margins (real first), the 16 actual route margins, their corresponding swapped means, 24 × 94 actual-fit test permutations and twelve previously used crossed routes. The CKA archives have axes molecular view (adaptive, fixed, descriptors), draw, linguistic arm, evaluation wording. The flip arrays address whole matched pairs. The follow-up reuses those arrays to remove an orthogonalized ordinal component.

**PRELIMINARY / EXPLORATORY** · Evaluation texts and atlas code were frozen at 6a62887. Atlas inputs and Lean checks were archived at e0711a2. Qwen ran at 2f6579c. The scoring protocol and implementation were locked at e83615b. The scoring commit d098ce0 included all language inputs. Results were archived at 42c503f. The post hoc follow-up ran at 86fa8df.
