"""Draw the two illustrated test pairs without consulting any prediction."""
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Geometry import Point2D
from rdkit.Chem import rdDepictor, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[3] / "results"


def draw(molecule, cid, highlight, bounds=None):
    canvas = rdMolDraw2D.MolDraw2DCairo(1110, 454)
    options = canvas.drawOptions()
    options.useBWAtomPalette()
    options.bondLineWidth = 4.0
    options.maxFontSize = 61
    options.padding = 0.052
    options.addStereoAnnotation = True
    if bounds:
        canvas.SetScale(1110, 454, *bounds)
    canvas.DrawMolecule(molecule, highlightAtoms=[highlight],
                        highlightAtomColors={highlight: (0.65, 0.90, 0.85)})
    canvas.FinishDrawing()
    (HERE / f"{cid}.png").write_bytes(canvas.GetDrawingText())


def substitution():
    archive = RESULTS / "molecular_2d_minimal_pairs/panel/pairs.json"
    pairs = json.loads(archive.read_bytes())
    pair = min((r for r in pairs if r["split"] == "test" and r["elements"] == [9, 17]),
               key=lambda r: len(r["smiles"][0]))
    assert pair["cid"] == [43663917, 43663914]
    a, b = [Chem.MolFromSmiles(s) for s in pair["smiles"]]
    rdDepictor.Compute2DCoords(a)
    assert a.GetNumAtoms() == b.GetNumAtoms()
    b.AddConformer(a.GetConformer(), assignId=True)
    for molecule, cid, z in zip((a, b), pair["cid"], (9, 17)):
        atom, = [x for x in molecule.GetAtoms() if x.GetAtomicNum() == z]
        draw(molecule, cid, atom.GetIdx())


def relocation(archive):
    pairs = json.loads(archive.read_bytes())
    pair = min((r for r in pairs if r["split"] == "test" and r["group"] == "2-4"),
               key=lambda r: (Chem.MolFromSmiles(r["smiles"][0]).GetNumHeavyAtoms(), r["cid"]))
    assert pair["cid"] == [114963343, 13488619]
    a, b = [Chem.MolFromSmiles(s) for s in pair["smiles"]]
    rdDepictor.Compute2DCoords(a)
    # Match the unchanged atoms by traversal order. Extend the chlorine bond radially.
    assert [x.GetSymbol() for x in a.GetAtoms()] == [x.GetSymbol() for x in b.GetAtoms()]
    b.AddConformer(a.GetConformer(), assignId=True)
    for molecule in (a, b):
        assert rdMolDescriptors.CalcMolFormula(molecule) == "C12H13ClO"
        cl, = [x for x in molecule.GetAtoms() if x.GetAtomicNum() == 17]
        site, = cl.GetNeighbors()
        row = molecule.GetConformer()
        adjacent = [x.GetIdx() for x in site.GetNeighbors() if x.GetIsAromatic()]
        pos = row.GetAtomPosition(site.GetIdx())
        ends = [row.GetAtomPosition(i) for i in adjacent]
        row.SetAtomPosition(cl.GetIdx(), pos * 3.0 - ends[0] - ends[1])
    coords = [tuple(x[:2]) for m in (a, b) for x in m.GetConformer().GetPositions()]
    x, y = zip(*coords)
    bounds = (Point2D(min(x), min(y) - 0.35), Point2D(max(x), max(y) + 0.35))
    for molecule, cid in zip((a, b), pair["cid"]):
        draw(molecule, cid, molecule.GetNumAtoms() - 1, bounds)


if __name__ == "__main__":
    substitution()
    relocation(RESULTS / "molecular_2d_positions/panel/pairs.json")
