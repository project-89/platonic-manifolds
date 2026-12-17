"""Offline display of the decision cells and measured replies."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2]/"results/geometry_of_number/turn_code"


def display(summary):
    source = {}
    for name,case in sorted(summary["cases"].items(),key=lambda p:int(p[0].split("_")[1])):
        totals = case["totals"]
        source[name] = dict(y=[r["signal"] for r in case["rows"][:4]],
                            scores=[totals[k] for k in ("exact","robust","local_robust")])
    data = dict(A=summary["calibration"][0], cases=source)
    page = (HERE/"comparison.html.in").read_text()
    return page.replace("{{DATA}}",json.dumps(data,allow_nan=False,separators=(",",":")))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true")
    ap.add_argument("--root",type=Path,default=RESULTS)
    args=ap.parse_args()
    html=display(json.loads((args.root/"run/report.json").read_text()))
    target=args.root/"comparison.html"
    if args.write:
        target.write_text(html)
    if target.read_text()!=html:
        raise ValueError("Stale turn code display")
    print("PASS turn code display")
