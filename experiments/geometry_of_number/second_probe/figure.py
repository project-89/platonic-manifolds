"""Build the offline two-observation comparison from saved rows and certificates."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2]/"results/geometry_of_number/second_probe"


def draw(r):
    numbers = []
    for arm in ("repeat","probe"):
        numbers.extend((len(r["totals"][arm]["complete"]),r["bounds"][arm]["maximum"]))
    conflicts = []
    for edge in r["bounds"]["repeat"]["conflicts"]:
        a,b = [r["rows"][edge[key]] for key in ("left","right")]
        conflicts.append([[s["wait"]/16,s["truth"],s["y"],s["z"]] for s in (a,b)])
    # Lead with a cross-wait ambiguity resolved by the locked rule, then a long same-wait failure.
    highlights = [(3.125,4.75),(11.5,11.5)]
    def rank(item):
        waits = (item[0][0],item[1][0])
        return (highlights.index(waits) if waits in highlights else len(highlights),waits)
    conflicts.sort(key=rank)
    data = dict(counts=numbers,n=len(r["by_wait"]),pairs=conflicts,
                scores=[r["totals"][k]["robust"] for k in ("repeat","probe")],total=len(r["rows"]))
    return (HERE/"comparison.html.in").read_text().replace(
        "{{DATA}}",json.dumps(data,allow_nan=False,separators=(",",":")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    page=draw(json.loads((DATA/"run/report.json").read_text()))
    path=DATA/"comparison.html"
    if args.write:
        path.write_text(page)
    if path.read_text()!=page:
        raise ValueError("Regenerate the second-probe figure")
    print("PASS two-observation comparison")
