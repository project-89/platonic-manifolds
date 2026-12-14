"""A side-by-side display of the locked transfer contrasts."""
import json
from pathlib import Path
import sys


def main(root,out):
    data=json.loads((root/"analysis/summary.json").read_bytes())
    rows={}
    for r in data["rows"]:
        label=r["setting"]+r["metric"]+r["group"]+r["target"]
        rows[label]=[round(x,7) for x in [*[r["controls"][k] for k in ("atlas","fixed","counts","fp")],
                                         r["jackknife_se"],r["shuffle"][-1]]]
    doc=Path(__file__).with_name("report.template.html").read_text()
    with out.open("x") as h:
        h.write(doc.replace("__ROWS__",json.dumps(rows,separators=(",",":"))))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
