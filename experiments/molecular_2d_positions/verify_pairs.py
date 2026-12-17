"""Independent site and graph checks for the L8 halophenyl pairs."""
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold


def _site(smiles, element, position):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or element not in ("F", "Cl", "Br"):
        raise ValueError("Invalid molecule or element")
    halogens = [a for a in mol.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53, 85, 117)]
    if len(halogens) != 1 or halogens[0].GetSymbol() != element:
        raise ValueError("Expected one halogen of the specified element")
    atom = halogens[0]
    if atom.GetDegree() != 1 or atom.GetBonds()[0].GetBondType() != Chem.BondType.SINGLE:
        raise ValueError("Halogen must be terminal")
    x, site = atom.GetIdx(), atom.GetNeighbors()[0].GetIdx()
    info = mol.GetRingInfo()
    ring = next((r for r in info.AtomRings() if site in r), ())
    atoms = [mol.GetAtomWithIdx(i) for i in ring]
    if len(ring) != 6 or any(a.GetAtomicNum() != 6 or not a.GetIsAromatic()
                            or info.NumAtomRings(a.GetIdx()) != 1 for a in atoms):
        raise ValueError("Expected an isolated benzene ring")
    # Identify position one from the sole attachment other than the halogen.
    origins = [a.GetIdx() for a in atoms for b in a.GetNeighbors()
               if b.GetIdx() not in ring and b.GetIdx() != x]
    if len(origins) != 1 or origins[0] == site:
        raise ValueError("Expected exactly two substituted ring carbons")
    # Shortest path length *including* endpoints equals the ring locant.
    locants = {i: len(Chem.GetShortestPath(mol, origins[0], i)) for i in ring if i != origins[0]}
    if locants[site] != position:
        raise ValueError("Reported position does not match the graph")
    return mol, x, site, locants


def verify_site(smiles, element, position):
    """Check an individual site without consulting a compound name or scaffold list."""
    try:
        _site(smiles, element, position)
    except ValueError:
        return False
    return True


def _move(mol, x, site, target):
    edited = Chem.RWMol(mol)
    edited.RemoveBond(x, site)
    edited.AddBond(x, target, Chem.BondType.SINGLE)
    for i in (site, target):
        carbon = edited.GetAtomWithIdx(i)
        carbon.SetNumExplicitHs(0)
        carbon.SetNoImplicit(False)
    Chem.SanitizeMol(edited)
    Chem.AssignStereochemistry(edited, cleanIt=True, force=True)
    return Chem.MolToSmiles(edited, isomericSmiles=True)


def verify_pairs(pairs):
    """Rebuild the second structure by relocating one atom in the first."""
    if not pairs:
        raise ValueError("Empty pairs")
    keys, scaffolds = set(), set()
    errors = []
    for i, row in enumerate(pairs):
        a, b = row["positions"]
        if a == b or row["scaffold"] in scaffolds:
            raise ValueError(f"Pair {i} repeats a position or scaffold")
        scaffolds.add(row["scaffold"])
        one, two = row["smiles"]
        first, x, site, locants = _site(one, row["element"], a)
        second = _site(two, row["element"], b)[0]
        for mol, key in zip((first, second), row["key"], strict=True):
            if key in keys or len(key) != 14 or Chem.MolToInchiKey(mol)[:14] != key:
                raise ValueError(f"Pair {i} has a wrong or repeated connectivity key")
            keys.add(key)
            core = MurckoScaffold.GetScaffoldForMol(mol)
            if (rdMolDescriptors.CalcNumRings(core) < 2 or
                    Chem.MolToSmiles(core, isomericSmiles=False) != row["scaffold"]):
                raise ValueError(f"Pair {i} has an inconsistent multiring scaffold")
        errors.append(abs(rdMolDescriptors.CalcExactMolWt(first) - rdMolDescriptors.CalcExactMolWt(second)))
        if (errors[-1] > 1e-9 or
                rdMolDescriptors.CalcMolFormula(first) != rdMolDescriptors.CalcMolFormula(second)):
            raise ValueError(f"Pair {i} has unequal formula or exact mass")
        expected = Chem.MolToSmiles(second, isomericSmiles=True)
        if not any(_move(first, x, site, j) == expected for j, p in locants.items() if p == b):
            raise ValueError(f"Pair {i} has another graph or stereochemical change")
    return dict(checked=len(pairs), molecules=len(keys), scaffolds=len(scaffolds),
                max_mass_error_da=max(errors))
