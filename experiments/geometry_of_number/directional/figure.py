"""Generate the standalone two-turn display using only the checked summary."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2]/"results/geometry_of_number/directional"
GROUPS = ["apart", "shared", "repeat_same", "repeat_opposed"]


def figure(report):
    view = {}
    for wait, section in report.items():
        view[wait] = {}
        for group in GROUPS:
            stats = section["groups"][group]
            values = {}
            for noise, summary in sorted(section["sweep"].items(), key=lambda x: float(x[0])):
                row = summary[group]
                values[noise] = [row["guaranteed"],row["known_site"],row["sampled"]["live"],
                                 row["alone"],row["sampled"]["sum"]]
            view[wait][group] = dict(n=stats["histories"], levels=values)
    raw = json.dumps(view,separators=(",", ":"),allow_nan=False)
    return (HERE/"comparison.html.in").read_text().replace("{{DATA}}",raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--data",type=Path,default=RESULTS)
    args = parser.parse_args()
    chart = figure(json.loads((args.data/"run/report.json").read_text()))
    output = args.data/"comparison.html"
    if args.write:
        output.write_text(chart)
    if output.read_text() != chart:
        raise ValueError("Regenerate directional figure")
    print("PASS directional display")
