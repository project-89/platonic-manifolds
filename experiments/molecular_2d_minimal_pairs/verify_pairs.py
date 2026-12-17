"""Check matched substitutions from the structures alone, independently of selection."""
from collections import Counter
from math import isclose

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold


def verify_pairs(pairs):
    """Reconstruct the first member by changing one atom of the second."""
    if not pairs:
        raise ValueError("Empty pair set")
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    table = Chem.GetPeriodicTable()
    keys, scaffolds = set(), set()
    similarities, errors = [], []
    for i, row in enumerate(pairs):
        za, zb = row["elements"]
        if za == zb or not {za, zb} <= {9, 17, 35}:
            raise ValueError(f"Pair {i} needs two distinct allowed halogens")
        first, second = [Chem.MolFromSmiles(s) for s in row["smiles"]]
        if row["scaffold"] in scaffolds:
            raise ValueError(f"Pair {i} repeats a scaffold")
        scaffolds.add(row["scaffold"])
        formulas, masses = [], []
        for mol, z, key in zip((first, second), (za, zb), row["key"], strict=True):
            if mol is None or len(Chem.GetMolFrags(mol)) != 1:
                raise ValueError(f"Pair {i} has an invalid or disconnected structure")
            if len(key) != 14 or key != Chem.MolToInchiKey(mol)[:14] or key in keys:
                raise ValueError(f"Pair {i} has a wrong or repeated connectivity key")
            keys.add(key)
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            if (rdMolDescriptors.CalcNumRings(scaffold) < 2 or
                    Chem.MolToSmiles(scaffold, isomericSmiles=False) != row["scaffold"]):
                raise ValueError(f"Pair {i} has a different or non-multiring scaffold")
            halogens = [a for a in mol.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53, 85, 117)]
            if len(halogens) != 1 or halogens[0].GetAtomicNum() != z or halogens[0].GetDegree() != 1:
                raise ValueError(f"Pair {i} has a wrong or non-unique terminal halogen")
            atom = halogens[0]
            attached = atom.GetNeighbors()[0]
            if (attached.GetAtomicNum() != 6 or not attached.GetIsAromatic() or
                    atom.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE):
                raise ValueError(f"Pair {i} lacks a single bond to aromatic carbon")
            formula = Counter(a.GetAtomicNum() for a in Chem.AddHs(mol).GetAtoms())
            del formula[z]
            formulas.append(formula)
            mass = (table.GetMassForIsotope(z, atom.GetIsotope()) if atom.GetIsotope()
                    else table.GetMostCommonIsotopeMass(z))
            masses.append(rdMolDescriptors.CalcExactMolWt(mol) - mass)
        errors.append(abs(masses[0] - masses[1]))
        if formulas[0] != formulas[1] or errors[-1] > 1e-6:
            raise ValueError(f"Pair {i} differs in composition beyond the halogen")
        sim = DataStructs.TanimotoSimilarity(morgan.GetFingerprint(first), morgan.GetFingerprint(second))
        if sim < 0.60 or not isclose(sim, row["similarity"], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Pair {i} fails the ECFP4 similarity check")
        similarities.append(sim)
        # The last atom inspected belongs to the second structure. Retain all stereo labels.
        atom.SetAtomicNum(za)
        Chem.SanitizeMol(second)
        if Chem.MolToSmiles(second, isomericSmiles=True) != Chem.MolToSmiles(first, isomericSmiles=True):
            raise ValueError(f"Pair {i} has a further graph or stereochemical difference")
    return dict(checked=len(pairs), molecules=len(keys), scaffolds=len(scaffolds),
                min_similarity=min(similarities), max_mass_error_da=max(errors))
