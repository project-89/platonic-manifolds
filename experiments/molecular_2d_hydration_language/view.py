"""Render the two questions from the primary and post hoc receipts."""
import json
from pathlib import Path
import sys

from .prepare import HERE


def chart():
    main,extra = [json.loads((HERE/k/"report.json").read_bytes()) for k in ("scores","followup")]
    panels = []
    for k in ("fresh","previous"):
        panel = main["panels"][k]
        bars = []
        for key,name in [("atlas","ZeroNN"),("qwen","Qwen 7B"),("ordinal","Order alone"),
                         ("shared","Band IDs"),("counts","Token counts"),
                         ("gaussian","Random tokens"),("permute","Shuffled atlas")]:
            row = panel["detail"][key]
            raw = f'{row["raw_credit"]:g}/{panel["n"]}' if "raw_credit" in row else "8 seeds"
            bars.append([name,100*row["accuracy"],raw])
        z = main["geometry"][k]["live"]["atlas"]
        cka = [z["raw"],z["after_equality"],extra["geometry"][k]["atlas"]["live"]]
        live = extra["transfer"][k]["raw_atlas"]
        panels.append(dict(bars=bars,cka=cka,live=f'{live["raw_credit"]:g}/{panel["n"]}'))
    return Path(__file__).with_name("chart.html").read_text().replace(
        "/*DATA*/",json.dumps(panels,separators=(",",":")))


if __name__=="__main__":
    f = HERE/"comparison.html"
    if sys.argv[1:]==["--write"]:
        f.write_text(chart())
    if f.read_text()!=chart():
        raise ValueError("Chart drift")
