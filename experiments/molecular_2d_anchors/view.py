"""Build a self-contained browser view from the anchor report."""
import json
from pathlib import Path
import sys


def render(report):
    source = Path(__file__).with_name("view.html").read_text()
    data = json.loads(report.read_bytes())
    # Per-path vectors remain in report.json and are not needed by the chart.
    for group in data["strata"].values():
        for view in ("state", "atlas", "decoder"):
            for row in group[view].values():
                paths = row.pop("path_scores")
                row["range"] = [min(paths),max(paths)]
    return source.replace("/*ANCHORS*/null", json.dumps(data,separators=(",",":"),allow_nan=False))


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(render(Path(sys.argv[1])))
