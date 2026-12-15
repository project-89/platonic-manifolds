"""Match archived pH 7.4 conformers to the sealed M2D-01 structural rows."""

from collections import Counter
import json

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from .adapter import ROOT, INPUTS, ELEMENTS, digest, require
from experiments.r3d_v1_molecular_resonance import r3d_v1_1_physics as v11
import r3d_v1_physics as v1  # v1.1 adds its legacy directory to sys.path


def _splits(items):
    base = ROOT / "results/molecular_2d_scaling"
    hashes = {name: h for h, name in (s.split() for s in (base / "receipts.sha256").read_text().splitlines())}

    def read(name):
        path = base / "raw" / name
        require(digest(path) == hashes["raw/" + name], f"Bad M2D-01 hash for {name}")
        return json.loads(path.read_bytes())

    meta = read("cohort.json")
    groups = [x["cluster_id"] for x in items]
    folds = np.asarray(meta["folds"])
    require(groups == meta["groups"] and len(folds) == len(items), "M2D-01 row mismatch")
    require(set(folds) == set(range(5)), "Missing or unexpected fold")

    splits = []
    for fold in range(5):
        test = np.flatnonzero(folds == fold).tolist()
        pool = np.flatnonzero(folds != fold)
        held = set(test)
        for key in ("id", "chembl_id", "ik14", "cluster_id", "bm_scaffold"):
            def values(ids):
                return {items[i][key] for i in ids
                        if key != "bm_scaffold" or items[i]["bm_scaffold_n_rings"] >= 2}
            require(values(test).isdisjoint(values(pool)), f"Overlap in {key}, fold {fold}")

        for draw in range(3):
            name = f"fold{fold}_draw{draw}.json"
            data = read(name)
            seed = 20261214 + 5 * draw + fold
            train = np.random.default_rng(seed).permutation(pool)[:768].tolist()
            require((data["fold"], data["draw"], data["seed"]) == (fold, draw, seed)
                    and len(train) == 768 and train == data["train"][:768]
                    and test == data["test"], f"Split differs in {name}")
            # The SHA seals the exact ordered pairs. Check eligibility without reading labels.
            require(all(i in held and j in held and i < j and groups[i] != groups[j]
                        for i, j in data["pairs"]), f"Invalid pair in {name}")
            splits.append(dict(fold=fold, draw=draw, seed=seed, n_train=len(train),
                               n_test=len(test), n_pairs=len(data["pairs"]),
                               sha256=hashes["raw/" + name]))
            if fold == draw == 0:
                prefix = train
    return splits, prefix, meta["molecules_per_element"]


def _conformer(item, saved, row):
    require(saved is not None, "missing conformer")
    require(saved["chembl_id"] == item["chembl_id"], "ChEMBL mismatch")
    require(row["parent_ik14"] == item["ik14"], "IK14 mismatch")
    mol, state = v11.pe11.protonate_molecule_zero_nn(item["smiles"], target_ph=7.4)
    require(not state["fallback_used"] and state["out_smiles"] == saved["ph74_smiles"],
            "pH state mismatch")
    require(mol.GetNumHeavyAtoms() == saved["n_heavy"] == item["n_heavy"], "heavy count mismatch")
    require(state["formal_charge"] == saved["Q_tot"], "formal charge mismatch")

    # Parsing the canonical pH string again would rearrange the atom indices.
    mh = Chem.AddHs(mol)
    z = np.array([a.GetAtomicNum() for a in mh.GetAtoms()])
    require(z.tolist() == saved["Z"] and set(z) <= ELEMENTS.keys(), "atom order or element mismatch")
    xyz, q = (np.asarray(saved[key], dtype=float) for key in ("coords", "charges"))
    require(xyz.shape == (len(z), 3) and q.shape == (len(z),)
            and np.isfinite(xyz).all() and np.isfinite(q).all(), "invalid coordinates or charges")
    lengths = [float(np.linalg.norm(xyz[b.GetBeginAtomIdx()] - xyz[b.GetEndAtomIdx()]))
               for b in mh.GetBonds()]
    row.update(n_atoms=len(z), n_h=int((z == 1).sum()), formal_charge=state["formal_charge"],
               min_bond_A=min(lengths), max_bond_A=max(lengths))
    require(0.70 <= min(lengths) and max(lengths) <= 2.60, "bond outside angstrom range")
    props = AllChem.MMFFGetMoleculeProperties(mh, mmffVariant="MMFF94s")
    require(props is not None, "missing MMFF94s typing")
    raw = np.array([props.GetMMFFPartialCharge(i) for i in range(len(z))])
    row["max_charge_error_e"] = float(np.max(np.abs(v11.symmetrize_enolate_charges(mh, raw) - q)))
    require(row["max_charge_error_e"] < 1e-6, "MMFF94s mismatch")
    return z, xyz, q, mh


def select_panel(rows, prefix):
    """Fix the ten row IDs before inspecting any coordinates or validation outcomes."""
    panel = []
    for z in sorted(ELEMENTS, reverse=True):
        pick = next((i for i in prefix if i not in panel and ELEMENTS[z] in rows[i]["symbols"]), None)
        require(pick is not None, f"No distinct training row for {ELEMENTS[z]}")
        panel.append(pick)
    return panel


def audit():
    cohort = ROOT / "experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json"
    archive = INPUTS / "r3d_v1_1_best_conformers.json"
    pins = json.loads((INPUTS / "r3d_v2_provenance.json").read_bytes())["artifact_hashes"]
    require(digest(cohort) == pins["v1_1_cohort_sha256"]
            and digest(archive) == pins["v1_1_best_conformers_sha256"], "R3D v2 hash mismatch")
    items = json.loads(cohort.read_bytes())["items"]
    require([x["id"] for x in items] == list(range(1011)), "M2D-01 cohort IDs changed")
    splits, prefix, expected = _splits(items)
    rows = []
    for item in items:
        parent = Chem.MolFromSmiles(item["smiles"])
        symbols = sorted({a.GetSymbol() for a in Chem.AddHs(parent).GetAtoms()})
        rows.append(dict(id=item["id"], chembl_id=item["chembl_id"], ik14=item["ik14"],
                         parent_ik14=Chem.MolToInchiKey(parent)[:14], symbols=symbols))
    panel = select_panel(rows, prefix)
    records = json.loads(archive.read_bytes())
    counts = Counter(x["idx"] for x in records)
    saved = {x["idx"]: x for x in records}
    geometries = {}
    for i, row in enumerate(rows):
        try:
            require(counts[i] <= 1, "duplicate conformer")
            z, xyz, q, mh = _conformer(items[i], saved.get(i), row)
            if i in panel:
                geometries[i] = (z, xyz, q, *v1.build_bond_length_graph_matrix(mh))
            row["status"] = "ok"
        except ValueError as exc:
            row["status"] = str(exc)

    total = Counter(s for row in rows for s in row["symbols"])
    valid = Counter(s for row in rows if row["status"] == "ok" for s in row["symbols"])
    by_element = {s: dict(total=total[s], valid=valid[s]) for s in sorted(total)}
    passed = len(records) == len(rows) and total == expected and all(r["status"] == "ok" for r in rows)
    return dict(rows=rows, splits=splits, panel=panel, by_element=by_element, passed=passed,
                cohort_sha256=pins["v1_1_cohort_sha256"],
                conformers_sha256=pins["v1_1_best_conformers_sha256"]), geometries
