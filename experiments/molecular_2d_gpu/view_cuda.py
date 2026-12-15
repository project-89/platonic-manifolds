"""Build an offline Qwen size comparison from the verified I4 pilot report."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1]/"results/molecular_2d_gpu/cuda"


def build(folder,inline=False):
    summary = json.loads((folder/"report.json").read_bytes())
    template = (HERE/"cuda.template.html").read_text()
    if inline:
        template = template[:template.index("/* standalone */")]+template[template.index("/* inline */"):]
    data = {}
    for size in sorted(summary["models"],key=float):
        model = summary["models"][size]
        data[size] = {}
        for task in ("state","raw_name","gain"):
            rows = model[task]["arms"]
            data[size][task] = {}
            for arm in ("live","zeronn","fixed","fp","random"):
                v = rows[arm]
                data[size][task][arm] = {
                    ctrl:[round(100*x,6) for x in (
                        v["mean"],rows[arm+"_"+ctrl]["mean"],
                        *(v["vs_control"][ctrl][t] for t in ("mean","low","high")))]
                    for ctrl in ("donor","shuffle")}
            for arm,other,contrast in (("live","fp","live_fp"), ("live","fixed","live_fixed"),
                                       ("zeronn","random","zeronn_random")):
                data[size][task][arm][other] = [round(100*x,6) for x in (
                    rows[arm]["mean"],rows[other]["mean"],
                    *(model[task][contrast][t] for t in ("mean","low","high")))]
    return template.replace("__DATA__",json.dumps(data,separators=(",",":")))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder",type=Path,default=DEST)
    cli.add_argument("--inline",action="store_true")
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    path = args.folder/"sizes.html"
    if args.inline:
        print(build(args.folder,True))
    elif args.write:
        with path.open("x") as out:
            out.write(build(args.folder))
    elif path.read_text()!=build(args.folder):
        raise ValueError("Viewer changed")
