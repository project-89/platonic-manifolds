"""Recompute the cumulative size reports and I4 bridge from the downloaded ZIPs."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .colab import BUNDLE, ORDER, SHA
from .compare import comparison
from .report import report


def verify(folder):
    if sha256(BUNDLE.read_bytes()).hexdigest() != SHA:
        raise ValueError("Changed input bundle")
    with ZipFile(BUNDLE) as z:
        pin = sha256(z.read("bundle.json")).hexdigest()
        commit = json.loads(z.read("bundle.json"))["commit"]
        specs = json.loads(z.read("models.json"))
        with np.load(BytesIO(z.read("inputs.npz"))) as d:
            ids, lengths = d["ids"], d["lengths"]
    sizes = [s for s in ORDER if (folder / f"qwen-{s}.zip").exists()]
    if not sizes or sizes!=ORDER[:len(sizes)]:
        raise ValueError("Need a completed prefix of the checkpoint sequence")
    with TemporaryDirectory() as temp:
        paths = []
        for size in sizes:
            path = Path(temp)/size
            path.mkdir()
            spec = specs[size]
            with ZipFile(folder / f"qwen-{size}.zip") as z:
                for name in ("run.json","scores.npz"):
                    (path/name).write_bytes(z.read(name))
                remote = json.loads(z.read("progress.json"))
            meta = json.loads((path/"run.json").read_text())
            if (meta["bundle_sha256"]!=pin or meta["commit"]!=commit or meta["size"]!=size
                    or meta["revision"]!=spec["revision"] or meta["cut"]!=(spec["layers"]+2)//4
                    or meta["precision"]!="BF16" or meta["device"]!="cuda"):
                raise ValueError(f"Unexpected checkpoint or settings at {size}")
            checks = meta["checks"]
            if any(checks[k]!=0 for k in ("before","prefix","head","noop")) or checks["zero_change"]<=0:
                raise ValueError("Failed intervention checks")
            with np.load(path/"scores.npz") as scores:
                np.testing.assert_array_equal(scores["ids"],ids)
                np.testing.assert_array_equal(scores["lengths"],lengths)
                if scores["states"].shape!=(63,6,spec["hidden"]) or not np.isfinite(scores["states"]).all():
                    raise ValueError("Invalid held-out states")
            paths.append(path)
            result = report(paths)
            if result!=remote:
                raise ValueError(f"Recomputed summary differs at {size}")
            print(size,meta["gpu"],meta["cut"],round(meta["seconds"],1),"seconds, summary reproduced")
        return {"report.json":result,"parity.json":comparison(paths[0])}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    for name,data in verify(args.folder).items():
        dest = args.folder/name
        if args.write:
            with dest.open("x") as out:
                json.dump(data,out,indent=1,sort_keys=True,allow_nan=False)
                out.write("\n")
        elif json.loads(dest.read_text())!=data:
            raise ValueError("Changed output "+name)
