"""Build the outside-observer illustration from the sealed report."""
import argparse
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2]/"results/geometry_of_number/offset_probe"


def extract(report):
    rows = report["rows"]["live"]
    pairs = []
    for a, b in zip(rows[:-1], rows[1:]):
        if a["signs"] != [1, 0]:
            continue
        if (b["signs"] != [-1, 0] or a["birth"] != b["birth"] or a["wait"] != b["wait"]):
            raise ValueError("pair mismatch")
        pairs.append(dict(birth=a["birth"], wait=a["wait"],
                          y=[b["y"], a["y"]], z=[b["z"], a["z"]],
                          truth=a["H"], prediction=a["read"]["clean"]["local"]["value"]))
    panel = report["results"]["live"]
    return dict(pairs=pairs, counts={k:[panel[k][e]["arms"]["local"]["protected"]
                                         for e in ("clean","precise","primary")]
                                     for k in ("early","late","active","retrospective")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    data = extract(json.loads((OUT/"run/report.json").read_text()))
    html = (HERE/"comparison.html.in").read_text().replace(
        "{{DATA}}", json.dumps(data, allow_nan=False, separators=(",",":")))
    target = OUT/"comparison.html"
    if ap.parse_args().write:
        target.write_text(html)
    if target.read_text() != html:
        raise ValueError("Stale offset illustration")
    print("PASS illustration matches the archived observations")
