"""Draw the three ChEMBL 37 structures in Figure 3, using RDKit 2025.09.1."""
from pathlib import Path
import json

from rdkit import Chem
from rdkit.Chem import Draw

here = Path(__file__).resolve().parent
panel = here.parents[2] / "results/molecular_2d_replication_gpu/panel/panel.json"
structures = {r["chembl_id"]: r["smiles"] for r in json.loads(panel.read_bytes())["rows"]}
(here / "figures").mkdir(exist_ok=True)
for cid in json.loads((here / "evidence.json").read_bytes())["example"]["ids"]:
    mol = Chem.MolFromSmiles(structures[cid])
    Draw.MolToImage(mol, size=(820, 410)).save(here / "figures" / (cid + ".png"))
