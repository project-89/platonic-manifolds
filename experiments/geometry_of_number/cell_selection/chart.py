"""Build the local panel from the locked report, with no dependence on a live server."""
from pathlib import Path
import argparse
import json

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2]/"results/geometry_of_number/cell_selection"


def build(report):
    rows = {}
    for key,r in report["cases"].items():
        rows[key] = {k:r["curve"][k] for k in ("smooth","opposite","uniform","clock_error")}
        rows[key]["wave_hits"] = r["wave_hits"]
    payload = dict(times=report["times"],cases=rows,n=len(report["seeds"]))
    return (HERE/"selection.html.in").read_text().replace("{{DATA}}",json.dumps(payload,allow_nan=False))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    args=ap.parse_args()
    html=build(json.loads((DEST/"run/report.json").read_bytes()))
    path=DEST/"selection.html"
    if args.write:
        path.write_text(html)
    if path.read_text()!=html:
        raise ValueError("Rendering differs from source")
    print("PASS selection chart")
