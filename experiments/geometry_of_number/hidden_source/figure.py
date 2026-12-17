"""Post-run comparison regenerated from the per-history predictions and answers."""
import argparse
import json
from pathlib import Path
import numpy as np

from ..living.run import read
from ..living.study import require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "results/geometry_of_number/hidden_source"


def extract(folder):
    report = json.loads((folder/"report.json").read_bytes())
    answers = read(folder, "answers")
    truth = answers["source"]
    labels = read(folder, "directions")
    labels["mixture"] = read(folder, "exact")["direction"]
    data = {}
    for m, row in report["policies"].items():
        order = read(folder, "ask_"+m)
        ranks = order["stop"][:, :-1]
        expected = (ranks*answers["posterior"]).sum(axis=1)
        actual = order["actual"]
        data[m] = {}
        for j, s in enumerate(report["labels"]+["all"]):
            mask = truth == j if j < 3 else np.ones(len(truth), bool)
            item = dict(conditional=float(expected[mask].mean()), sampled=float(actual[mask].mean()))
            require(all(row[s][key] == v for key, v in item.items()), "rank mismatch")
            if m in labels:
                predicted = labels[m]
                item["correct"] = int((predicted[mask] == truth[mask]).sum())
                item["n"] = int(mask.sum())
                recall = report["direction"][m]
                target = recall["recall"][j] if j < 3 else recall["balanced"]
                require(abs(item["correct"]/item["n"]-target) < 1e-12, "label mismatch")
            data[m][s] = item
    return data


def build():
    data = dict(strong=extract(ROOT/"run"), weak=extract(ROOT/"weak/run"))
    template = (HERE/"comparison.html.in").read_text()
    return template.replace("@@DATA@@", json.dumps(data, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    path = ROOT/"comparison.html"
    content = build()
    if parser.parse_args().write:
        path.write_text(content)
    require(content == path.read_text(), "figure drift")
    print("PASS chart reconstructed from archived answers and labels")
