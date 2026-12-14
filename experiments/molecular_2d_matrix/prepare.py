"""Freeze structure inputs and language probes, without scoring."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

import numpy as np
import rdkit
from rdkit import Chem, DataStructs as DS, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from experiments.molecular_2d_scaling import cohort
from experiments.zero_nn_e7_frontier.build_e7_frozen_artifacts import compute_rdkit_physics

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
SEED = 891214
SOURCES = {
    "shard_001.parquet": "b0bf7e091bf045042270dacad7a7717170b4196bd16d294f488528be8fb173d9",
    "pubchem.csv": "c88de899767ee0467f8ed1bb63aac8759a06cd7ea0f856330976f305f0de4918",
    "spectral_prefix.npz": "45115d02c6e72e24f6fce5c851a5b49e9d4b8c67e828e4fcc9926b265ef5c404",
    "gpt2_tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
}
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def digest(f):
    with f.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, sort_keys=True, indent=1)
        stream.write("\n")


def clean():
    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()
    if git("status", "--porcelain"):
        raise RuntimeError("Requires a clean checkout")
    return git("rev-parse", "HEAD")


def components(mol):
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    scaf = (Chem.MolToSmiles(scaffold, isomericSmiles=False)
            if len(Chem.GetSSSR(scaffold)) >= 2 else "")
    return Chem.MolToInchiKey(mol)[:14], scaf, MORGAN.GetFingerprint(mol)


def screen(row):
    i, sm, text = row
    if not sm or "." in sm or not text or not 4 <= len(text) <= 640:
        return
    m = Chem.MolFromSmiles(sm)
    if m is None or not 6 <= m.GetNumHeavyAtoms() <= 50:
        return
    key, scaf, fp = components(m)
    if len(key) == 14:
        return (str(i), sm, text, key, scaf), fp


def features(row):
    p = compute_rdkit_physics(row[1])
    if p is None or p["ik14"] != row[3]:
        raise ValueError("Unstable connectivity " + row[0])
    return b"".join(DS.BitVectToBinaryText(p[k]) for k in ("fp4", "fp6", "maccs")), p["desc"]


def as_batches(path):
    import pyarrow.parquet as pq
    cols = ["CID", "SMILES", "iupac"]
    for block in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=cols):
        yield list(zip(*(block.column(i).to_pylist() for i in range(3))))


def prose_batches(path):
    with path.open(newline="") as f:
        records = [(d["inchikey"], d["standardized_molecule"], d["description"].strip())
                   for d in csv.DictReader(f) if d["description"].startswith("The molecule ")]
    ids = np.random.default_rng(SEED).permutation(len(records))
    for a in range(0, len(ids), 4096):
        yield [records[j] for j in ids[a:a+4096]]


def cohort_inputs(src, pool):
    raw = json.loads(cohort.sources()[0].read_bytes())["items"]
    folds = cohort.grouped_folds(np.array([t["cluster_id"] for t in raw]))
    tr = cohort.training(0, 0, folds, cohort.EXTRA)[0][:768]
    te = np.flatnonzero(folds == 0)
    keys = {t["ik14"] for t in raw}
    scaffolds, fps = set(), []
    panels = {}
    for name, ids in [("drug_test", te), ("drug_train", tr)]:
        rows = []
        for i in ids:
            item = raw[i]
            key, scaffold, fp = components(Chem.MolFromSmiles(item["smiles"]))
            if key != item["ik14"]:
                raise ValueError("Historical fingerprint mismatch")
            rows.append((item["chembl_id"], item["smiles"], item["subject"], key, scaffold))
            if name == "drug_test":
                fps.append(fp)
                if scaffold:
                    scaffolds.add(scaffold)
        panels[name] = rows
    for name, batches, test, train in [
        ("prose", prose_batches(src/"pubchem.csv"), 256, 4096),
        ("iupac", as_batches(src/"shard_001.parquet"), 512, 100000),
    ]:
        refs, queries, texts = [], [], set()
        for batch in batches:
            for record in pool.map(screen, batch, chunksize=120):
                if record is None:
                    continue
                row, fp = record
                i, _, text, key, scaf = row
                if name == "prose" and i != key:
                    continue
                normalized = " ".join(text.lower().split())
                if key in keys or normalized in texts or scaf in scaffolds:
                    continue
                if len(queries) < test and not scaf:
                    continue
                if max(DS.BulkTanimotoSimilarity(fp, fps)) >= .4:
                    continue
                keys.add(key)
                texts.add(normalized)
                if len(queries) < test:
                    queries.append(row)
                    fps.append(fp)
                    scaffolds.add(scaf)
                else:
                    refs.append(row)
                if len(refs) == train:
                    break
            print(name, len(queries), len(refs), flush=True)
            if len(refs) == train:
                break
        if len(refs) != train:
            raise ValueError("Insufficient eligible " + name)
        panels[name+"_test"], panels[name+"_train"] = queries, refs
    return panels


def prepare(src, out, workers):
    import pyarrow
    import tokenizers
    stamp = clean()
    for name, pin in SOURCES.items():
        if digest(src/name) != pin:
            raise ValueError(name)
    out.mkdir(exist_ok=False)
    save(out/"lock.json", dict(commit=stamp, inputs=SOURCES, rdkit=rdkit.__version__,
                               pyarrow=pyarrow.__version__, numpy=np.__version__,
                               tokenizers=tokenizers.__version__, seed=SEED))
    order = ("iupac_train", "iupac_test", "drug_train", "drug_test", "prose_train", "prose_test")
    with ProcessPoolExecutor(workers) as pool:
        panels = cohort_inputs(src, pool)
        rows, bounds = [], {}
        for k in order:
            bounds[k] = [len(rows), len(rows)+len(panels[k])]
            rows.extend(panels[k])
        save(out/"bounds.json", bounds)
        with (out/"cohort.jsonl").open("x") as f:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=f)
        desc, fp = np.empty((len(rows), 15)), np.zeros((len(rows), 536), np.uint8)
        for i, (packed, x) in enumerate(pool.map(features, rows, chunksize=100)):
            fp[i, :len(packed)] = np.frombuffer(packed, np.uint8)
            desc[i] = x
            if i % 5000 == 0:
                print("E7c", i, flush=True)
        if not np.isfinite(desc).all():
            raise ValueError("Non-finite descriptors")
        np.save(out/"descriptors.npy", desc)
        np.save(out/"bits.npy", fp)
    tokenizer = tokenizers.Tokenizer.from_file(str(src/"gpt2_tokenizer.json"))
    ids = []
    for i in range(0, len(rows), 2048):
        enc = tokenizer.encode_batch([" "+r[2] for r in rows[i:i+2048]], add_special_tokens=False)
        ids.extend(t.ids for t in enc)
    with (out/"tokens.npz").open("xb") as f:
        np.savez(f, keys=np.concatenate(ids).astype(np.int32),
                 offsets=np.cumsum([0]+[len(r) for r in ids]))
    save(out/"manifest.json", {p.name:digest(p) for p in sorted(out.iterdir())})
    print("Ready", bounds, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", default=6, type=int)
    a = ap.parse_args()
    prepare(a.src, a.out, a.workers)
