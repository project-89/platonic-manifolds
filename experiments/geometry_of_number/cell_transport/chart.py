"""Generate the self-contained figure from the preserved score sheet."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2]/"results/geometry_of_number/cell_transport"


def build(report):
    payload = {key:dict(hits=row["hits"][-1],smooth=row["means"]["smooth"][-1],
                       gain=row["means"]["mean_gain"][-1],uniform=row["means"]["uniform"][-1],
                       rank=row["means"]["rank_proxy"][-1])
               for key,row in report["cases"].items()}
    template = (HERE/"selection.html.in").read_text()
    return template.replace("{{DATA}}",json.dumps(payload,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    path = DEST/"selection.html"
    chart = build(json.loads((DEST/"run/report.json").read_text()))
    if sys.argv[1:]==["--write"]:
        path.write_text(chart)
    if path.read_text()!=chart:
        raise ValueError("Chart differs from report")
    print("PASS transport chart")
