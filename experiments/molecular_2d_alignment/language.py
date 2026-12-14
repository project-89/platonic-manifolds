"""Freeze just the token rows needed for offline M2D-L1 replay."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from experiments.molecular_2d_scaling.cohort import ROOT, sources

HERE = Path(__file__).resolve().parent
TEXT = HERE / "language.npz"
TOKENIZER = ROOT / "experiments/exp_next_15_multimodel_harvesting/cache/gpt2_tokenizer.json"
ATLASES = {"20m": "atlas_v2_local_smoke_20m", "1b": "atlas_v2_1b_multidomain"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze():
    from tokenizers import Tokenizer
    if digest(TOKENIZER) != "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6":
        raise ValueError("Unexpected GPT-2 tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    cohort = json.loads(sources()[0].read_bytes())["items"]
    phrases = json.loads((HERE / "mechanisms.json").read_bytes())["phrases"]
    if len(phrases) != len(cohort):
        raise ValueError("Mechanism rows misaligned")

    def encode(text):
        return tok.encode(" " + text, add_special_tokens=False).ids

    names = [encode(i["subject"]) for i in cohort]
    mechanism = [[encode(p) for p in row] for row in phrases]
    vocab = np.unique([t for seq in names + sum(mechanism, []) for t in seq])
    data = dict(ids=vocab, names=json.dumps(names), phrases=json.dumps(mechanism))
    for tag, folder in ATLASES.items():
        src = ROOT / "atlases" / folder
        manifest = json.loads((src / "manifest.json").read_bytes())
        f = src / "atlas_manifold_v2.npz"
        if digest(f) != manifest["files"][f.name]["sha256"]:
            raise ValueError("Atlas digest mismatch")
        with np.load(f) as z:
            if str(z["train_sha256"]) != manifest["stream_sha256"]:
                raise ValueError("Atlas stream mismatch")
            data[tag + "_spec"] = z["z_spec_d768"][vocab]
            data[tag + "_freq"] = z["p1"][vocab]
            if tag == "1b":
                data["cc"] = z["z_cc_d512"][vocab]
    with TEXT.open("xb") as out:
        np.savez_compressed(out, **data)


def unit(x):
    length = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(length, 1e-15)


def prepare_text():
    """Use the paper's subject-only leading space and SIF. Never fit to molecule rows."""
    with np.load(TEXT, allow_pickle=False) as f:
        data = dict(f)
    ids = data["ids"]
    names = [[seq] for seq in json.loads(str(data["names"]))]
    phrases = json.loads(str(data["phrases"]))
    forms = [tuple(sorted(map(tuple, row))) for row in phrases]
    keys = {form: i for i, form in enumerate(sorted(set(forms) - {()}))}
    mech_id = np.array([keys.get(form, -1) for form in forms])

    def pool(rows, w, freq):
        w = w * (1e-4 / (1e-4 + np.maximum(freq, 1e-12)))[:, None]
        z = np.zeros((len(rows), w.shape[1]))
        for i, sentences in enumerate(rows):
            if sentences:
                vecs = [w[np.searchsorted(ids, s)].sum(0) for s in sentences]
                z[i] = unit(np.stack(vecs)).mean(0)
        return unit(z)

    views, missing = {}, {}
    for tag in ATLASES:
        spec = data[tag + "_spec"].astype(float)
        freq = data[tag + "_freq"]
        for d in ((768,) if tag == "20m" else (64, 256, 768)):
            # Packed as two individually normalized 384D halves, stored at fp16.
            w = np.hstack([unit(a[:, :d // 2]) for a in np.hsplit(spec, 2)]) / np.sqrt(2.)
            label = tag + "_" + str(d)
            views[label] = pool(names, w, freq)
            missing[label] = dict(zero_tokens=int((~w.any(1)).sum()),
                                  zero_names=int((~views[label].any(1)).sum()))
            if tag == "1b" and d == 768:
                views["mech"] = pool(phrases, w, freq)
    random = unit(np.random.default_rng(20261214).standard_normal((len(ids), 768)))
    views["random"] = pool(names, random, freq)
    views["mech_random"] = pool(phrases, random, freq)
    views["cc512"] = pool(names, data["cc"].astype(float), freq)
    if any(not np.isfinite(z).all() for z in views.values()):
        raise ValueError("Nonfinite text view")
    return views, mech_id, missing


if __name__ == "__main__":
    freeze()
