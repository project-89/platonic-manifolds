"""Frozen 2D inputs and nested, structure-grouped development splits."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = HERE.parent / "r3d_v1_molecular_resonance"
CACHE = ARCHIVE / "cache"
SEED = 20261214
DRAWS = 3
FOLDS = 5
DIMS = (16, 32, 64, 128, 256)
SIZES = (128, 256, 512, 768)
EXTRA = 512
ALL_SIZES = (*SIZES, SIZES[-1] + EXTRA)
TARGETS = {"bare": "H_biomedbert_bare", "scrambled": "H_biomedbert_scrambled"}


def sources():
    manifest = HERE / "inputs.sha256"
    paths = []
    for line in manifest.read_text().splitlines():
        expected, name = line.split()
        path = ROOT / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input mismatch {name}")
        paths.append(path)
    return paths


def grouped_folds(groups):
    """Place whole groups largest first, randomizing ties, then balance row counts."""
    rng = np.random.default_rng(SEED)
    sizes = Counter(groups)
    loads = np.zeros(FOLDS, dtype=int)
    assignment = {}
    for g in sorted(rng.permutation(sorted(sizes)), key=lambda g: -sizes[g]):
        f = int(loads.argmin())
        assignment[g] = f
        loads[f] += sizes[g]
    return np.array([assignment[g] for g in groups])


def training(fold, draw, folds, n_extra):
    """A uniform, label-blind permutation within each pool. The draws share folds."""
    seed = SEED + FOLDS * draw + fold
    rng = np.random.default_rng(seed)
    main = rng.permutation(np.flatnonzero(folds != fold))[:SIZES[-1]]
    extra = len(folds) + rng.permutation(n_extra)[:EXTRA]
    if len(main) != SIZES[-1] or len(extra) != EXTRA:
        raise ValueError("Insufficient distinct structures")
    return np.r_[main, extra], seed


def supplementary(pages, items, fps):
    """Exclude overlaps against *every* cohort row, independent of fold or outcome."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    sys.path.insert(0, str(ARCHIVE))
    from protonation_engine_v1_1 import standardize_for_protonation

    ids = {x["chembl_id"] for x in items}
    keys = {x["ik14"] for x in items}
    rings = {x["bm_scaffold"] for x in items if x["bm_scaffold_n_rings"] >= 2}
    extra = []
    for path in pages:
        for m in json.loads(path.read_bytes())["molecules"]:
            sm = (m.get("molecule_structures") or {}).get("canonical_smiles")
            cid = m["molecule_chembl_id"]
            if not sm or cid in ids:
                continue
            mol = standardize_for_protonation(sm)
            key = Chem.MolToInchiKey(mol)[:14]
            if not 4 <= mol.GetNumHeavyAtoms() <= 50 or not key or key in keys:
                continue
            keys.add(key)
            scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            if scaf in rings or max(DataStructs.BulkTanimotoSimilarity(fp, fps)) >= 0.40:
                continue
            extra.append(dict(chembl_id=cid, smiles=Chem.MolToSmiles(mol), ik14=key,
                              bm_scaffold=scaf))
    return extra


def prepare():
    from rdkit import Chem, DataStructs, __version__ as version
    from experiments.zero_nn_e7_frontier.build_e7_frozen_artifacts import compute_rdkit_physics, s0
    from scipy.sparse import csr_matrix

    cohort, language, provenance, *pages = sources()
    prov = json.loads(provenance.read_bytes())
    if (prov["cohort_sha256"] != sha256(cohort.read_bytes()).hexdigest()
            or prov["lang_npz_sha256"] != sha256(language.read_bytes()).hexdigest()):
        raise ValueError("Language row provenance mismatch")
    items = json.loads(cohort.read_bytes())["items"]
    if [x["id"] for x in items] != list(range(1011)):
        raise ValueError("Cohort row ordering changed")
    with np.load(language, allow_pickle=False) as archive:
        targets = {key: archive[name] for key, name in TARGETS.items()}
    if any(len(x) != len(items) or not np.isfinite(x).all() for x in targets.values()):
        raise ValueError("Bad frozen target")

    phys = [compute_rdkit_physics(x["smiles"]) for x in items]
    extra = supplementary(pages, items, [p["fp4"] for p in phys])
    phys.extend(compute_rdkit_physics(x["smiles"]) for x in extra)
    rows = items + extra
    for i, (p, x) in enumerate(zip(phys, rows)):
        if p is None or p["ik14"] != x["ik14"]:
            raise ValueError(f"Connectivity mismatch at row {i}")
    desc = np.stack([p["desc"] for p in phys])

    def sims(key):
        fps = [p[key] for p in phys]
        return np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])

    # These three similarities are pair-local. No whole-cohort centering or scaling.
    t4 = sims("fp4")
    kernel = 0.45 * t4 + 0.25 * sims("fp6") + 0.20 * sims("maccs")
    classes, labels = np.unique([x["object"] for x in items], return_inverse=True)
    groups = np.array([x["cluster_id"] for x in items])
    folds = grouped_folds(groups)
    strict = np.zeros(len(items), dtype=bool)
    checks = []
    for f in range(FOLDS):
        te = np.flatnonzero(folds == f)
        tr = np.r_[np.flatnonzero(folds != f), np.arange(len(items), len(rows))]
        highest = float(t4[np.ix_(te, tr)].max())
        keys = {rows[i]["ik14"] for i in tr}
        rings = {rows[i]["bm_scaffold"] for i in tr}
        scaffolds = {phys[i]["gen_scaffold"] for i in tr}
        for i in te:
            x = items[i]
            if (highest >= 0.4 or x["ik14"] in keys or
                    (x["bm_scaffold_n_rings"] >= 2 and x["bm_scaffold"] in rings)):
                raise ValueError(f"Structure leakage in fold {f}")
            g = phys[i]["gen_scaffold"]
            strict[i] = bool(g) and g not in scaffolds and not x["has_inn_stem_v3"]
        checks.append(dict(held_out=len(te), max_t4=highest, strict=int(strict[te].sum())))
    coverage = Counter()
    for x in items:
        mol = Chem.AddHs(Chem.MolFromSmiles(x["smiles"]))
        coverage.update({a.GetSymbol() for a in mol.GetAtoms()})
    meta = dict(rdkit=version, labels=labels.tolist(), classes=classes.tolist(),
                groups=groups.tolist(), folds=folds.tolist(), strict=strict.tolist(),
                extra_ids=[x["chembl_id"] for x in extra], checks=checks,
                molecules_per_element=dict(sorted(coverage.items())))
    # Negative control. The dictionary just indexes literal n-grams, with no IDF.
    vocab, i, j = {}, [], []
    for row, item in enumerate(items):
        for gram in sorted(set(s0.tokenize_subject_name_ngrams(item["subject"]))):
            i.append(row)
            j.append(vocab.setdefault(gram, len(vocab)))
    binary = csr_matrix((np.ones(len(i)), (i, j)))
    names = (binary @ binary.T).toarray()
    lengths = np.sqrt(names.diagonal())
    names = names / np.outer(lengths, lengths)
    np.fill_diagonal(names, 0)
    return meta, (kernel, desc, targets, names)
