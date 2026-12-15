"""Standalone and inline views of the first rotation, without any Qwen outcomes."""
import argparse
import json
from pathlib import Path


def build(root,inline=False):
    data = json.loads((root/"bridge/report.json").read_bytes())["strata"]
    items = []
    for kind,name in (("stem","Name stem · 822 drugs"),("atc","Therapeutic class · 81 drugs")):
        rows = []
        for arm,tag in (("live","Live 2D"),("fixed","Fixed edges"),("fp","ECFP4"),
                        ("gaussian","Gaussian × 8"),("shuffle","Shuffled × 4")):
            d = data[kind][arm]
            rows.append([tag,*[[100*v[k] for k in ("mean","low","high")]
                               for v in (d["accuracy"],d["live_minus"])]])
        items.append([name,rows])
    template = Path(__file__).with_name("bridge_view.html").read_text()
    if inline:
        template = template[:template.index("/* offline */")]+template[template.index("/* shared */"):]
    return template.replace("/* DATA */",json.dumps(items))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--inline",action="store_true")
    args = cli.parse_args()
    args.out.write_text(build(args.root,args.inline))
