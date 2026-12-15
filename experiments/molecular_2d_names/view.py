"""Build an offline matched-pair explorer, including the separate task denominators."""
import argparse
import json
from .panel import HERE, RESULTS


def build(inline=False):
    html = (HERE/"names.template.html").read_text()
    results = json.loads((RESULTS/"raw/summary.json").read_text())["endpoints"]
    if inline:
        html = html[:html.index("/* standalone */")] + html[html.index("/* inline */"):]
        html = html.split("<!-- local -->")[0]+"</body></html>"
    else:
        data = json.loads((RESULTS/"panel/panel.json").read_text())
        pairs = [dict(e, donor=[data["rows"][e[key]] for key in ("i","j")])
                 for e in data["pairs"]]
        html = html.replace("__PAIRS__",json.dumps(pairs).replace("<",r"\u003c"))
    return html.replace("__DATA__",json.dumps(results,separators=(",",":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inline",action="store_true")
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    page = build(args.inline)
    path = RESULTS/"names.html"
    if args.inline:
        print(page)
    elif args.write:
        with path.open("x") as f:
            f.write(page)
    elif path.read_text() != page:
        raise ValueError("Viewer mismatch")
    else:
        print("PASS exact rebuild")
