"""Standalone, fully local I4 fixed-donor and symmetric contrast viewer."""
import argparse
import json
from .analysis import extract, load_panel, subset
from .panel import HERE, RESULTS


def build(inline=False):
    template = (HERE/"triples.template.html").read_text()
    if inline:
        template = template[:template.index("/* standalone */")]+template[template.index("/* inline */"):]
    panel = load_panel()
    summary = json.loads((RESULTS/"raw/summary.json").read_bytes())["endpoints"]
    data = {}
    for endpoint in summary:
        ix = subset(panel,endpoint)
        blocks = extract(RESULTS/"raw",endpoint,ix)
        rows = []
        for i in ix:
            triple = panel["triples"][i]
            people = [panel["rows"][j] for j in triple["ids"]]
            rows.append(dict(names=[r["subject"] for r in people],label=triple["label"],
                             answers=[r["mechanism"] for r in people] if endpoint=="mechanism" else None,
                             common=triple["common"],tc=triple["close"],tf=triple["far"]))
        arms = {}
        for k in ("live","fixed","fp","zeronn","random","live_shuffle","live_donor","spelling","name","native"):
            item = summary[endpoint]["arms"][k]
            arms[k] = {}
            for key,values in zip(("focal","paired"),blocks[k]):
                entry = item[key]
                arms[k][key] = dict(mean=[entry[j]["mean"] for j in ("close","far")],
                                    delta=entry["delta"],credit=entry["credit"],
                                    by_triple=values.mean(0).round(8).tolist())
        data[endpoint] = dict(arms=arms,rows=rows)
    return template.replace("__DATA__",json.dumps(data,separators=(",",":")).replace("<",r"\u003c"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--inline",action="store_true")
    opt = cli.parse_args()
    dest = RESULTS/"triples.html"
    if opt.inline:
        print(build(True))
    elif opt.write:
        with dest.open("x") as out:
            out.write(build())
    elif dest.read_text()!=build():
        raise ValueError("Changed viewer")
    else:
        print("Viewer reproduced")
