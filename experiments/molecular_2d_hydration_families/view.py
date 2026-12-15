"""Make the offline chart from the audited score summary."""
import json
from pathlib import Path
import sys

from .panel import HERE


def chart():
    data = json.loads((HERE/"scores/report.json").read_bytes())["panels"]
    groups = [
        ("indirect","43 indirect","Both collections carry equal weight. The Qwen map gets 15 of 20 right when logP points the wrong way."),
        ("reversals","20 reversals","Here the molecule with higher logP has the more favorable transfer. Each pair is part of the 43 indirect comparisons."),
        ("sander_V","18 Sander","Both molecules in each pair share a citation. Fifteen pairs come from one compilation."),
        ("ufz_2","25 UFZ","These estimates use vapor pressure and solubility. Each pair shares a source category."),
        ("ufz_1","7 direct","Direct measurements only. Balancing changes 4 of 7 to 70% because only two pairs agree with logP."),
        ("distant","22 distant","Neither structure is a close fingerprint match to any earlier hydration molecule."),
        ("screened","40 screened","This excludes two conflicting estimates and one reactive anhydride."),
    ]
    arms = [("qwen","Adaptive → Qwen"),("fixed_qwen","Fixed → Qwen"),("fp_qwen","ECFP4 → Qwen"),
            ("descriptors_qwen","Descriptors → Qwen"),("atlas","Adaptive → ZeroNN"),
            ("descriptors_atlas","Descriptors → ZeroNN")]
    panels = []
    for key,title,note in groups:
        p = data["indirect" if key=="reversals" else key]
        bars = []
        for k,label in arms:
            v = p["arms"][k]
            if key=="reversals":
                v = v["strata"]["reverses"]
            bars.append([label,round(100*v["accuracy"],4),f'{v["raw_credit"]:g}/{v["n"]}'])
        panels.append(dict(title=title,note=note,bars=bars))
    template = Path(__file__).with_name("chart.html").read_text()
    return template.replace("/*DATA*/",json.dumps(panels,separators=(",",":")))


if __name__=="__main__":
    output = HERE/"comparison.html"
    if sys.argv[1:]==["--write"]:
        output.write_text(chart())
    if output.read_text()!=chart():
        raise ValueError("Chart drift")
