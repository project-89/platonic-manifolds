"""Render the original and edited fits with shared axes and a real held-out example."""
from pathlib import Path
import json
import sys

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from .panel import verify


def report(panel, analysis, out):
    for d in (panel, analysis):
        verify(d)
    data = json.loads((analysis/"decision.json").read_bytes())
    pairs = json.loads((panel/"pairs.json").read_bytes())
    pair = min((p for p in pairs if p["split"]=="test" and p["group"]=="2-4"),
               key=lambda p:(Chem.MolFromSmiles(p["smiles"][0]).GetNumHeavyAtoms(),p["cid"]))
    assert pair["element"]=="Cl" and pair["cid"]==[114963343,13488619]
    assert {CalcMolFormula(Chem.MolFromSmiles(s)) for s in pair["smiles"]}=={"C12H13ClO"}
    rows = {}
    for key, cal in data["calibrations"].items():
        edits = data["interventions"][key]
        rows[key] = dict(original=cal["assignment"]["mean"],
                         masked=edits["mask"]["chemistry"]["mean"],
                         swapped=edits["targeted"]["chemistry"]["mean"],
                         **{k:v["assignment"] for k,v in cal["arms"].items() if k!="chemistry"},
                         single=cal["individual"]["overall"]["mean"],
                         both=cal["arms"]["chemistry"]["both"])
    page = Path(__file__).with_name("comparison.html.in").read_text()
    with out.open("x") as f:
        f.write(page.replace("@DATA@",json.dumps(rows,sort_keys=True)).replace("@N@",str(data["n"])))


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
