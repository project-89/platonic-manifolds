"""Offline position and depth comparison, using only archived scores."""
import argparse
import json
from pathlib import Path

from .panel import HERE, RESULTS


def build(raw, inline=False):
    report = {stage: json.loads((raw/stage/"scores.json").read_text())
              for stage in ("calibration","validation","transfer")
              if (raw/stage/"scores.json").exists()}
    if (raw.parent/"directions.json").exists():
        rows = json.loads((raw.parent/"directions.json").read_text())["rows"]
        report["directions"] = {k:dict(mean=v["assignment"]["mean"],
                                       models={tag:dict(mean=a) for tag,a in v["models"].items()},
                                       cosine=v["cosine"]["mean"]) for k,v in rows.items()}
    page = (HERE/"sites.template.html").read_text()
    if inline:
        page = page[:page.index("/* standalone */")] + page[page.index("/* inline */"):]
        page = page.split("<!-- local -->")[0] + "</body></html>"
    return page.replace("__DATA__",json.dumps(report, separators=(",",":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inline", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--raw", type=Path, default=RESULTS/"raw")
    args = p.parse_args()
    page = build(args.raw, args.inline)
    path = RESULTS/"sites.html"
    if args.inline:
        print(page)
    elif args.write:
        with path.open("x") as f:
            f.write(page)
    elif page != path.read_text():
        raise ValueError("Changed viewer")
    else:
        print("PASS exact viewer")
