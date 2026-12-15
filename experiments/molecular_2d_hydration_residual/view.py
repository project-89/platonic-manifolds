"""Render I5J, with the locked fresh panel shown first."""
import json
from pathlib import Path
import sys

from .panel import HERE

ARMS = (("descriptor","Descriptors"),("raw","2D manifold"),("residual","After subtraction"),
        ("perp","After projection"),("joint","Descriptors + A"),("perp_joint","Descriptors + B"))
PANELS = (("fresh","39 indirect"),("reverse","16 reversals"),("screened","38 screened"),
          ("distant","14 distant"),("direct","5 direct"),("previous","43 earlier"))


def chart():
    data = json.loads((HERE/"scores/report.json").read_bytes())["panels"]
    results = []
    for k,title in PANELS:
        p = data[k]
        item = dict(title=title)
        for model in ("qwen","atlas"):
            a = p[model]["arms"]
            item[model] = [[title,100*a[key]["accuracy"],f'{a[key]["raw_credit"]:g}/{p["n"]}']
                           for key,title in ARMS]
        results.append(item)
    return Path(__file__).with_name("chart.html").read_text().replace(
        "/*DATA*/",json.dumps(results,separators=(",",":")))


if __name__=="__main__":
    output = HERE/"comparison.html"
    if sys.argv[1:]==["--write"]:
        output.write_text(chart())
    if output.read_text()!=chart():
        raise ValueError("Chart drift")
