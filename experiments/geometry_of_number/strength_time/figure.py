"""Rebuild the comparison strictly from the saved report."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]/"results/geometry_of_number/strength_time"


def extract(r):
    out = dict(waits=sorted({c["wait"] for c in r["cells"]}),cells=[],panels={})
    arms = ["local","remote","clock","repeat","global","matched","far"]
    for c in r["cells"]:
        out["cells"].append({k:c["scores"][k]["robust"] for k in arms})
    for panel in ("changed","pooled"):
        p = r[panel]
        out["panels"][panel] = {k:[len(p["scores"][k]["cells"]),p["bounds"][k]["maximum"],
                                     p["scores"][k]["clean"],p["scores"][k]["robust"]]
                                for k in arms}
    return out


def build(report):
    data = json.dumps(extract(report),allow_nan=False,separators=(",",":"))
    return (HERE/"comparison.html.in").read_text().replace("{{DATA}}",data)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write",action="store_true")
    args = ap.parse_args()
    target = ROOT/"comparison.html"
    page = build(json.loads((ROOT/"run/report.json").read_text()))
    if args.write:
        target.write_text(page)
    if target.read_text()!=page:
        raise ValueError("Stale R-U9 comparison")
    quiet = json.loads((ROOT/"quiet.json").read_text())
    centers = {t["offset"] for t in quiet["triples"]}
    rows = [{k:r[k] for k in ("w","offset","early","late")} for r in quiet["rows"]
            if r["cue"]==0 and r["mode"]=="live" and r["offset"] in centers]
    quiet_page = (HERE/"quiet.html.in").read_text().replace(
        "{{QUIET}}",json.dumps(rows,allow_nan=False,separators=(",",":")))
    if args.write:
        (ROOT/"quiet.html").write_text(quiet_page)
    if (ROOT/"quiet.html").read_text()!=quiet_page:
        raise ValueError("Stale quiet illustration")
    print("PASS strength and time comparison and quiet diagnostic")
