"""I5F. Take one anonymous physical description per new PubChem identity."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
from rdkit import Chem, DataStructs
from tokenizers import Tokenizer

from experiments.molecular_2d_anchors.measure import panel as i5_panel
from experiments.molecular_2d_contrasts.measure import load_panel
from experiments.molecular_2d_differences.prepare import design as i5d
from experiments.molecular_2d_orientation.prepare import design as i5e
from experiments.molecular_2d_replication_gpu.panel import history
from experiments.molecular_2d_matrix.prepare import ROOT, SOURCES, clean, components, digest, save

TIER = "PRELIMINARY / EXPLORATORY"
HERE = ROOT/"results/molecular_2d_properties"
SEED = 891731
BUDGET = 96
PREFIX = "Properties:"
LIQUID = set("liquid oil".split())
SOLID = set("solid powder crystal crystals flakes granules needles pellets".split())
WORDS = set("""
a an as is it the to or and in with of at under its from very slightly faintly nearly almost
light pale dark deep clear cloudy opaque translucent transparent bright shiny pure fine coarse
soft hard waxy viscous volatile oily thick thin fuming crystalline amorphous powdery granular
hygroscopic odorless odourless colorless colourless white off-white yellow orange green red
brown black gray grey blue violet pink tan beige amber reddish yellowish greenish brownish
bluish pinkish straw colored coloured pale-yellow yellow-brown red-brown yellow-orange
characteristic distinctive mild strong sharp sweet fruity pleasant unpleasant aromatic
pungent faint sour fishy floral musty irritating odor smell odour bitter taste point room
normal temperature temperatures pressure air conditions water readily soluble insoluble
miscible immiscible sparingly practically freely moderately partially completely only
sinks floats denser dense less more than
""".split()) | LIQUID | SOLID
HEAD = re.compile(r"^(?:the molecule (?:appears as|is)|it is) (?:an? )?(.+)\.$")


def extract(description):
    # Accept an entire predicate or reject it. Never delete unrecognized words inside it.
    accepted = set()
    for sentence in re.split(r"(?<=[.!?])\s+", " ".join(description.lower().split())):
        match = HEAD.fullmatch(sentence)
        if not match:
            continue
        text = match[1].replace(",", " ")
        words = text.split()
        bag = set(words)
        if not bag <= WORDS or bool(bag & LIQUID) == bool(bag & SOLID):
            continue
        state = "liquid" if bag & LIQUID else "solid"
        accepted.add((state, " ".join(words)+"."))
    return next(iter(accepted)) if len(accepted)==1 else None


def inventory(qwen, base, *older):
    _, past, *_ = history(base, *older)
    for prior in (i5_panel(), load_panel(), i5d()[0], i5e()[0]):
        past.update(row["ik14"] for row in prior["rows"])
    for k in ("pubchem.csv","gpt2_tokenizer.json"):
        if digest(base/k)!=SOURCES[k]:
            raise ValueError(k)
    file = qwen/"tokenizer.json"
    spec = json.loads((ROOT/"experiments/molecular_2d_gpu/models.json").read_bytes())["7"]
    if digest(file)!=spec["files"][file.name]:
        raise ValueError("Tokenizer mismatch")
    q = Tokenizer.from_file(str(file))
    g = Tokenizer.from_file(str(base/"gpt2_tokenizer.json"))
    prefix = q.encode(PREFIX,add_special_tokens=False).ids
    rows = []
    with (base/"pubchem.csv").open(newline="") as stream:
        for i,r in enumerate(csv.DictReader(stream)):
            key = r["inchikey"][:14]
            sm = r["standardized_molecule"]
            if key in past or not sm or "." in sm:
                continue
            pair = extract(r["description"])
            if pair is None:
                continue
            mol = Chem.MolFromSmiles(sm)
            if mol is None or not 4<=mol.GetNumHeavyAtoms()<=50:
                continue
            ik, ring, fp = components(mol)
            if ik!=key or len(ik)!=14:
                continue
            state, text = pair
            ids = q.encode(PREFIX+" "+text,add_special_tokens=False).ids
            if ids[:len(prefix)]!=prefix:
                raise ValueError("Tokenization boundary")
            rows.append((dict(csv_index=i, ik14=ik, smiles=sm, scaffold=ring, text=text,
                              state=state, heavy=mol.GetNumHeavyAtoms(), qwen=len(ids)-len(prefix),
                              atlas=len(g.encode(" "+text,add_special_tokens=False).ids)),fp))
    return rows, len(past)


def allocate(pool, history_count):
    rng = np.random.default_rng(SEED)
    kept, fps = [], []
    keys, rings, texts = set(),set(),set()
    for idx in rng.permutation(len(pool)):
        r, fp = pool[idx]
        if r["text"] in texts or r["ik14"] in keys or r["scaffold"] in rings:
            continue
        if fps and max(DataStructs.BulkTanimotoSimilarity(fp,fps)) >= .70:
            continue
        keys.add(r["ik14"])
        texts.add(r["text"])
        if r["scaffold"]:
            rings.add(r["scaffold"])
        kept.append(r)
        fps.append(fp)
    refs = []
    buckets = defaultdict(lambda: {"solid":[], "liquid":[]})
    counts = dict(solid=0,liquid=0)
    for r in kept:
        label = r["state"]
        counts[label] += 1
        if counts[label] <= BUDGET//2:
            refs.append(r)
        else:
            buckets[r["qwen"],r["atlas"]][label].append(r)
    if len(refs)!=BUDGET:
        raise ValueError("Insufficient paired references")
    test = []
    for _, labels in sorted(buckets.items()):
        for j in range(0,min(map(len,labels.values()))-1,2):
            test.extend(labels["liquid"][j:j+2]+labels["solid"][j:j+2])
    return dict(tier=TIER,seed=SEED,history=history_count,extracted=len(pool),eligible=counts,
                references=BUDGET,blocks=len(test)//4,rows=refs+test,
                source="liuganghuggingface/pubchem-mol-text", revision="3314680bb34241083e5edf9cc1c6b87c0be6e934",
                source_sha256=SOURCES["pubchem.csv"])


if __name__=="__main__":
    commit = clean()
    dest = Path(sys.argv[1])
    p = allocate(*inventory(*map(Path,sys.argv[2:])))
    dest.mkdir()
    save(dest/"panel.json",p)
    save(dest/"lock.json",dict(tier=TIER,commit=commit,sha256=digest(dest/"panel.json")))
    print({k:p[k] for k in ("history","extracted","eligible","references","blocks")},digest(dest/"panel.json"))
