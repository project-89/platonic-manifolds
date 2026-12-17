"""Render a post hoc worked example and the locked comparisons from the archives."""
import argparse
import json
from pathlib import Path

from ..living.run import read
from ..living.study import require

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "results/geometry_of_number"


def extract():
    src = DATA/"compatibility/run"
    base = json.loads((src/"report.json").read_bytes())["pooled"]
    stress = json.loads((DATA/"compatibility_tie/run/report.json").read_bytes())["primary"]
    # Illustrative choice made after the run. Same held triple, same number of witnesses.
    x, y, z = 130, 150, 245
    key = read(src,"key_98201")
    ext = key["B"]
    require(((ext[len(ext)*3//4:] == [x,y,z]).all(axis=1)).any(), "example not held")
    for name, status in [("A",0), ("B",1)]:
        item = read(src, name+"_98201")
        require(item["lookup"][x,y] < 0 and item["status"][x,y] == status and
                item["votes"][x,y] == 9 and item["offer"][x,y] == z and
                item["profile"][x,y] == 2223 and (2223 in item["catalogue"]) == bool(status),
                "worked example")
    ordinary = []
    for budget in (1,2,3):
        c = base["cases"][f"ordinary{budget}"]
        ordinary.append([c["genuine"],c["offered_true"],c["correct"],c["offered_false"],c["false"]])
    change = [sum(row[k] for row in base["change"].values())
              for k in ("total","both","fixed","swapped","identical")]
    return dict(ordinary=ordinary, change=change, fresh=[stress[k] for k in
                ("total","selected","arbitrary","first","second")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    target = DATA/"compatibility/comparison.html"
    html = (HERE/"comparison.html.in").read_text().replace("{{DATA}}", json.dumps(extract()))
    if parser.parse_args().write:
        target.write_text(html)
    require(target.read_text() == html, "figure differs")
    print("PASS paired example and figure")
